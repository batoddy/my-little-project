"""Donmus bir ajan_v5.0 SB3 PPO (.zip) modelini bvr-sim kontrolcusu olarak ucurur.
Hem sinavda Mavi ajan olarak (insight.py aciklamali BVR-Viewer kaydiyla) hem de
IOSM / PFSP Self-Play'de Kirmizi rakip olarak kullanilir."""
from __future__ import annotations

import functools
from collections import Counter
from pathlib import Path

from stable_baselines3 import PPO

from bvr_pilots.controller import DECISION_CHANNELS, ENGAGEMENT_CHANNELS, decision_annotations, engagement_annotations
from bvr_pilots.picture import Picture
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput
from otopilot_agent.agent_pilots import AgentPilot
from otopilot_agent.env.actions import (
    ACTION_COUNT,
    ACTION_NAMES,
    THROTTLE_COUNT,
    THROTTLE_NAMES,
    build_actions,
)
from otopilot_agent.env.observation import (
    ObservationState,
    build_observation,
    observation_feature_names,
)
from otopilot_agent.training.insight import (
    INSIGHT_COLUMNS,
    agent_annotate,
    decision_channels,
    decision_insights,
    insight_columns,
)
from otopilot_agent.env.scenarios import AMMO_COUNT, DECISION_TICKS, DURATION_S, FIRE_CONFIRM_STEPS, FIRE_COOLDOWN_S

STRAIGHT_INDEX = 4


@functools.lru_cache(maxsize=24)
def load_v5_model(model_path_str: str) -> PPO:
    return PPO.load(model_path_str, device="cpu")


class V5ModelController(Controller):
    """tam-1 (129 girdi) + [9 turns x 3 itki x 2 ates] donmus model kontrolcusu."""

    wants_all_packets = False
    decision_every_ticks = 1

    def __init__(
        self,
        aircraft_id: str,
        model_path: str | Path,
        deterministic: bool = True,
        record_insights: bool = False,
        duration_s: float = DURATION_S,
        decision_ticks: int = DECISION_TICKS,
        collect_obs_stride: int = 0,
    ):
        self.aircraft_ids = (aircraft_id,)
        self.model_path = str(Path(model_path).resolve())
        self.model = load_v5_model(self.model_path)
        self.deterministic = deterministic
        self.record_insights = record_insights
        self.duration_s = duration_s
        self.decision_ticks = decision_ticks
        self.collect_obs_stride = int(collect_obs_stride)

        self.agent_pilot = AgentPilot(build_actions(), fire_cooldown_s=FIRE_COOLDOWN_S, fire_confirm_steps=FIRE_CONFIRM_STEPS)
        self.picture: Picture | None = None
        self.obs_state = ObservationState()
        self.feature_names = observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
        self._annotate = agent_annotate(tuple(INSIGHT_COLUMNS)) if record_insights else decision_annotations

        self.last_turn_action = STRAIGHT_INDEX
        self.last_throttle_action = THROTTLE_COUNT - 1
        self.action_counter: Counter[int] = Counter()
        self.throttle_counter: Counter[int] = Counter()
        self._decision_idx = 0
        self.collected_obs: list = []

    def start(self, hello, packets):
        aid = self.aircraft_ids[0]
        aircraft_types = {a["id"]: a["type"] for a in hello["aircraft"]}
        self.picture = Picture(AMMO_COUNT, aircraft_types)
        self.picture.update(packets[aid], 0.0)
        self.obs_state.reset()
        self.obs_state.update(self.picture)

        channels = list(decision_channels(INSIGHT_COLUMNS)) if self.record_insights else list(DECISION_CHANNELS)
        declared = {c["key"] for c in channels}
        channels += [c for c in ENGAGEMENT_CHANNELS if c["key"] not in declared]
        return {
            aid: ControllerInfo(
                name=Path(self.model_path).stem,
                kind="rl",
                version="v5.0",
                decision_every_ticks=1,
                channels={aid: channels},
            )
        }

    def decide(self, tick, time_s, packets):
        aid = self.aircraft_ids[0]
        self.picture.update(packets[aid], time_s)
        self.agent_pilot.on_step(self.picture)

        if tick % self.decision_ticks == 0:
            can_fire_now = self.agent_pilot.can_fire_now(self.picture)
            time_frac = min(time_s / max(self.duration_s, 1.0), 1.0)
            cd_frac = min(self.agent_pilot.cooldown_remaining_s(time_s) / max(FIRE_COOLDOWN_S, 1.0), 1.0)
            confirm_frac = min(self.agent_pilot.fire_request_streak / max(FIRE_CONFIRM_STEPS, 1), 1.0)

            obs = build_observation(
                self.picture,
                last_action=self.last_turn_action,
                action_count=ACTION_COUNT,
                time_fraction=time_frac,
                cooldown_fraction=cd_frac,
                can_fire_now=can_fire_now,
                fire_confirm_fraction=confirm_frac,
                last_throttle=self.last_throttle_action,
                throttle_count=THROTTLE_COUNT,
                obs_state=self.obs_state,
            )
            if self.collect_obs_stride > 0 and (self._decision_idx % self.collect_obs_stride == 0):
                self.collected_obs.append(obs.copy())
            self._decision_idx += 1

            action, _ = self.model.predict(obs, deterministic=self.deterministic)
            turn_idx, thr_idx, fire_idx = int(action[0]), int(action[1]), int(action[2])
            if not can_fire_now:
                fire_idx = 0

            if self.record_insights:
                ins = decision_insights(self.model, obs[None, :])
                cols = insight_columns(ins, 0, self.feature_names, is_fire_unlocked=can_fire_now)
                cols["agent_fire_request"] = int(fire_idx)
                self.agent_pilot.insight = cols

            self.agent_pilot.select(turn_idx, thr_idx, fire_idx)
            self.last_turn_action = turn_idx
            self.last_throttle_action = thr_idx
            self.action_counter[turn_idx] += 1
            self.throttle_counter[thr_idx] += 1

        decision = self.agent_pilot.decide(self.picture)
        flight = {k: v for k, v in decision.command.to_sim(aid).items() if k != "id"}
        launch = [{"target_id": decision.fire_target_id}] if decision.fire_target_id else []
        annotations = {}
        if self.record_insights:
            annotations = {**engagement_annotations(self.picture), **self._annotate(decision)}
        return {aid: ControllerOutput(flight=flight, launch=launch, annotations=annotations)}

    def finish(self, tick, outcome):
        pass


def v5_model_controller(aircraft_id: str, scenario: dict, path: str, deterministic: bool = True, record_insights: bool = True):
    """simulator/main.py --controller blue=model:<yol.zip> icin v5 kontrolcu fabrikasi."""
    duration_s = float(scenario.get("world", {}).get("duration_s", DURATION_S))
    return V5ModelController(
        aircraft_id,
        path,
        deterministic=deterministic,
        record_insights=record_insights,
        duration_s=duration_s,
    )
