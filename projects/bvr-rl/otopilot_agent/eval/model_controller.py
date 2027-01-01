"""Donmus bir SB3 PPO (.zip) modelini (hem v5 MLP hem v6 GRU sensorlu) bvr-sim kontrolcusu olarak ucurur.
Model tipini otomatik algilar:
  - MaskedActorCriticPolicy  -> tam-1 (129 girdi, hafizasiz)
  - RecurrentAsymmetricPolicy -> tam-2-sensor (100 girdi, GRU(128) hafizali, YALNIZCA Aktor calisir — sifir hile!)
"""
from __future__ import annotations

import functools
from collections import Counter
from pathlib import Path

import torch
from stable_baselines3 import PPO

from bvr_pilots.controller import DECISION_CHANNELS, ENGAGEMENT_CHANNELS, decision_annotations, engagement_annotations
from bvr_pilots.picture import Picture
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput
from otopilot_agent.agent_pilots import AgentPilot
from otopilot_agent.env.actions import (
    ACTION_COUNT,
    ACTION_NAMES,
    FIRE_INDEX,
    THROTTLE_COUNT,
    THROTTLE_NAMES,
    build_actions,
)
from otopilot_agent.env.observation import (
    ObservationState,
    build_observation,
    observation_feature_names,
)
from otopilot_agent.env.observation_sensor import (
    SensorObservationState,
    build_sensor_observation,
    build_truth_packet,
    build_truth_state,
    sensor_observation_feature_names,
)
from otopilot_agent.env.reward import V5RewardConfig, compute_step_reward, picture_energy_potential
from otopilot_agent.env.scenarios import AMMO_COUNT, DECISION_TICKS, DURATION_S, FIRE_CONFIRM_STEPS, FIRE_COOLDOWN_S, is_both_winchester
from otopilot_agent.training.insight import (
    INSIGHT_COLUMNS,
    agent_annotate,
    decision_channels,
    decision_insights,
    insight_columns,
    recurrent_decision_insights,
)
from otopilot_agent.training.policy_gru import RecurrentAsymmetricPolicy

STRAIGHT_INDEX = 4


def _realistic_radar_range_nm(own_type: str, enemy_type: str | None) -> float | None:
    """simulator/data/aircraft/<tip>.yaml uzerinden gercekci radar tespit menzili (NM)."""
    try:
        from simulator.data import load_aircraft
        own_prof = load_aircraft(own_type.lower())
        enemy_prof = load_aircraft((enemy_type or own_type).lower())
        ref_nm = float(own_prof.radar["ref_range_nm"])
        ref_rcs = float(own_prof.radar["ref_rcs_m2"])
        return round(ref_nm * (float(enemy_prof.rcs_m2) / ref_rcs) ** 0.25, 2)
    except Exception:
        return None


@functools.lru_cache(maxsize=24)
def load_v5_model(model_path_str: str) -> PPO:
    """Hem v5 (MLP) hem v6 (GRU) SB3 .zip modellerini sorunsuz yukler."""
    return PPO.load(model_path_str, device="cpu")


def is_recurrent_model(model_or_path: PPO | str | Path) -> bool:
    m = model_or_path if isinstance(model_or_path, PPO) else load_v5_model(str(Path(model_or_path).resolve()))
    return isinstance(m.policy, RecurrentAsymmetricPolicy)


class V5ModelController(Controller):
    """Hem tam-1 (MLP, 129) hem tam-2-sensor (GRU, 100) donmus model kontrolcusu."""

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
        dead_reckon_max_s: float = 30.0,
        reward_cfg: V5RewardConfig | None = None,
    ):
        self.aircraft_ids = (aircraft_id,)
        self.model_path = str(Path(model_path).resolve())
        self.model = load_v5_model(self.model_path)
        self.is_recurrent = isinstance(self.model.policy, RecurrentAsymmetricPolicy)
        self.deterministic = deterministic
        self.record_insights = record_insights
        # YALNIZCA kayit telemetrisi (Asimetrik Kritik V(s) ve adim odulu) icin tum paketleri alir;
        # aktorun gozlemi ve karari kesinlikle YALNIZCA packets[aid] kullanir (sifir hile!).
        self.wants_all_packets = bool(record_insights)
        self.duration_s = duration_s
        self.decision_ticks = decision_ticks
        self.collect_obs_stride = int(collect_obs_stride)
        self.dead_reckon_max_s = float(dead_reckon_max_s)
        self.reward_cfg = reward_cfg or V5RewardConfig()

        self.agent_pilot = AgentPilot(build_actions(), fire_cooldown_s=FIRE_COOLDOWN_S, fire_confirm_steps=FIRE_CONFIRM_STEPS)
        self.picture: Picture | None = None
        self._truth_picture: Picture | None = None
        self.obs_state = ObservationState()
        self._truth_obs_state = ObservationState()
        self.sensor_obs_state = SensorObservationState()
        self._h_state: torch.Tensor | None = None
        self.feature_names = observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
        self.sensor_feature_names = sensor_observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
        self._annotate = agent_annotate(tuple(INSIGHT_COLUMNS)) if record_insights else decision_annotations
        self._radar_range_nm: float | None = None

        self.last_turn_action = STRAIGHT_INDEX
        self.last_throttle_action = THROTTLE_COUNT - 1
        self.action_counter: Counter[int] = Counter()
        self.throttle_counter: Counter[int] = Counter()
        self._decision_idx = 0
        self.collected_obs: list = []
        self._reward_phi: float = 0.0
        self._reward_total: float = 0.0
        self._reward_pitbull_slots: set[int] = set()
        self._prev_reward_pitbull_count: int = 0
        self._external_reward_cols: dict | None = None
        self._has_reward_step: bool = False

    def set_reward_insight(self, step_parts: dict[str, float], total_return: float) -> None:
        """eval.py gibi dis telemetriden hesaplanan odul kalemlerini kayda aktarir."""
        step_sum = sum(float(v) for v in step_parts.values())
        cols = {f"agent_reward_{k}": round(float(v), 4) for k, v in step_parts.items()}
        cols["agent_step_reward"] = round(step_sum, 4)
        cols["agent_return"] = round(float(total_return), 4)
        self._external_reward_cols = cols

    def start(self, hello, packets):
        aid = self.aircraft_ids[0]
        aircraft_types = {a["id"]: a["type"] for a in hello["aircraft"]}
        enemy_id = next((a["id"] for a in hello["aircraft"] if a["id"] != aid), None)
        self._radar_range_nm = _realistic_radar_range_nm(aircraft_types[aid], aircraft_types.get(enemy_id))
        self.picture = Picture(AMMO_COUNT, aircraft_types, dead_reckon_max_s=self.dead_reckon_max_s)
        self.picture.update(packets[aid], 0.0)
        self.obs_state.reset()
        self._truth_obs_state.reset()
        self.sensor_obs_state.reset()
        self._truth_picture = None
        if self.record_insights and self.is_recurrent and getattr(self.model.policy, "asymmetric_critic", False):
            other_pkt = next((p for k, p in packets.items() if k != aid), None)
            if other_pkt is not None:
                self._truth_picture = Picture(AMMO_COUNT, aircraft_types, dead_reckon_max_s=self.dead_reckon_max_s)
                self._truth_picture.update(build_truth_packet(packets[aid], other_pkt), 0.0)
                self._truth_obs_state.update(self._truth_picture)
        if self.is_recurrent:
            self.sensor_obs_state.update(self.picture)
            self._h_state = self.model.policy.init_hidden(1, self.model.policy.device)
        else:
            self.obs_state.update(self.picture)
        self._reward_phi = picture_energy_potential(self.picture, self.reward_cfg)
        self._reward_total = 0.0
        self._reward_pitbull_slots = set()
        self._prev_reward_pitbull_count = 0
        self._external_reward_cols = None
        self._has_reward_step = False

        channels = list(decision_channels(INSIGHT_COLUMNS)) if self.record_insights else list(DECISION_CHANNELS)
        declared = {c["key"] for c in channels}
        channels += [c for c in ENGAGEMENT_CHANNELS if c["key"] not in declared]
        return {
            aid: ControllerInfo(
                name=Path(self.model_path).stem,
                kind="rl",
                version="v6.0" if self.is_recurrent else "v5.0",
                decision_every_ticks=1,
                channels={aid: channels},
            )
        }

    def _compute_internal_reward_cols(self, packets: dict, time_s: float) -> dict:
        """main.py gibi eval.py disinda alinan kayitlarda adim/toplam odulu hesaplar."""
        aid = self.aircraft_ids[0]
        other_pkt = next((p for k, p in packets.items() if k != aid), None)
        if other_pkt is None:
            return {}
        for m in self.picture.own_missiles:
            if m.state == "in_flight" and m.is_pitbull:
                self._reward_pitbull_slots.add(m.slot)
        new_pit = len(self._reward_pitbull_slots) - self._prev_reward_pitbull_count
        self._prev_reward_pitbull_count = len(self._reward_pitbull_slots)
        if not self._has_reward_step:
            self._has_reward_step = True
            return {"agent_step_reward": 0.0, "agent_return": 0.0}
        own_hp = float(packets[aid]["own"]["health"])
        enemy_hp = float(other_pkt["own"]["health"])
        winchester = is_both_winchester(packets)
        is_over = (time_s >= self.duration_s) or (own_hp <= 0.0) or (enemy_hp <= 0.0) or winchester
        parts, self._reward_phi = compute_step_reward(
            phi_before=self._reward_phi,
            picture_after=self.picture,
            is_agent_down=(own_hp <= 0.0),
            is_enemy_down=(enemy_hp <= 0.0),
            is_episode_over=is_over,
            new_pitbull_count=new_pit,
            cfg=self.reward_cfg,
        )
        step_sum = sum(parts.values())
        self._reward_total += step_sum
        cols = {f"agent_reward_{k}": round(float(v), 4) for k, v in parts.items()}
        cols["agent_step_reward"] = round(float(step_sum), 4)
        cols["agent_return"] = round(float(self._reward_total), 4)
        return cols

    def _recurrent_insight(
        self,
        obs,
        h_before,
        fire_idx: int,
        can_fire_now: bool,
        packets: dict,
        time_s: float,
        time_frac: float,
        cd_frac: float,
        confirm_frac: float,
    ) -> dict:
        """GRU aktoru icin |gradyan x girdi| onem paylari + yalniz telemetri icin Asimetrik Kritik V(s)."""
        aid = self.aircraft_ids[0]
        truth_state = None
        if self._truth_picture is not None:
            other_pkt = next((p for k, p in packets.items() if k != aid), None)
            if other_pkt is not None:
                self._truth_picture.update(build_truth_packet(packets[aid], other_pkt), time_s)
                truth_state = build_truth_state(
                    self._truth_picture,
                    obs,
                    last_action=self.last_turn_action,
                    action_count=ACTION_COUNT,
                    time_fraction=time_frac,
                    cooldown_fraction=cd_frac,
                    can_fire_now=can_fire_now,
                    fire_confirm_fraction=confirm_frac,
                    last_throttle=self.last_throttle_action,
                    throttle_count=THROTTLE_COUNT,
                    truth_obs_state=self._truth_obs_state,
                )
        ins = recurrent_decision_insights(self.model, obs, h_before, truth_state=truth_state)
        cols = insight_columns(ins, 0, self.sensor_feature_names, is_fire_unlocked=can_fire_now)
        cols["agent_fire_request"] = int(fire_idx)
        return cols

    def decide(self, tick, time_s, packets):
        aid = self.aircraft_ids[0]
        self.picture.update(packets[aid], time_s)
        self.agent_pilot.on_step(self.picture)

        if tick % self.decision_ticks == 0:
            can_fire_now = self.agent_pilot.can_fire_now(self.picture)
            time_frac = min(time_s / max(self.duration_s, 1.0), 1.0)
            cd_frac = min(self.agent_pilot.cooldown_remaining_s(time_s) / max(FIRE_COOLDOWN_S, 1.0), 1.0)
            confirm_frac = min(self.agent_pilot.fire_request_streak / max(FIRE_CONFIRM_STEPS, 1), 1.0)

            if self.is_recurrent:
                obs = build_sensor_observation(
                    self.picture,
                    last_action=self.last_turn_action,
                    action_count=ACTION_COUNT,
                    time_fraction=time_frac,
                    cooldown_fraction=cd_frac,
                    can_fire_now=can_fire_now,
                    fire_confirm_fraction=confirm_frac,
                    last_throttle=self.last_throttle_action,
                    throttle_count=THROTTLE_COUNT,
                    obs_state=self.sensor_obs_state,
                )
                h_before = self._h_state
                action, self._h_state = self.model.policy.predict_action_only(obs, h_before, deterministic=self.deterministic)
            else:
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
                action, _ = self.model.predict(obs, deterministic=self.deterministic)

            if self.collect_obs_stride > 0 and (self._decision_idx % self.collect_obs_stride == 0):
                self.collected_obs.append(obs.copy())
            self._decision_idx += 1

            turn_idx, thr_idx, fire_idx = int(action[0]), int(action[1]), int(action[2])
            if not can_fire_now:
                fire_idx = 0

            if self.record_insights:
                if self.is_recurrent:
                    cols = self._recurrent_insight(
                        obs, h_before, fire_idx, can_fire_now, packets, time_s, time_frac, cd_frac, confirm_frac
                    )
                else:
                    ins = decision_insights(self.model, obs[None, :])
                    cols = insight_columns(ins, 0, self.feature_names, is_fire_unlocked=can_fire_now)
                    cols["agent_fire_request"] = int(fire_idx)
                reward_cols = (
                    self._external_reward_cols
                    if self._external_reward_cols is not None
                    else self._compute_internal_reward_cols(packets, time_s)
                )
                cols.update(reward_cols)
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
            annotations = {
                **engagement_annotations(self.picture, radar_range_nm=self._radar_range_nm),
                **self._annotate(decision),
            }
        return {aid: ControllerOutput(flight=flight, launch=launch, annotations=annotations)}

    def finish(self, tick, outcome):
        pass


def v5_model_controller(aircraft_id: str, scenario: dict, path: str, deterministic: bool = True, record_insights: bool = True):
    """simulator/main.py --controller blue=model:<yol.zip> icin kontrolcu fabrikasi (v5/v6 otomatik)."""
    duration_s = float(scenario.get("world", {}).get("duration_s", DURATION_S))
    return V5ModelController(
        aircraft_id,
        path,
        deterministic=deterministic,
        record_insights=record_insights,
        duration_s=duration_s,
    )
