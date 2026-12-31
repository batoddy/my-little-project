"""1v1 2D BVR Gymnasium egitim ortami (hem v5 sensörsuz MLP hem v6 sensorlu GRU + Asimetrik Kritik).

  - v5 (sensors=False): Box(129) gozlem (tam-1)
  - v6 (sensors=True, asymmetric_critic=True): Dict({"obs": Box(100), "state": Box(134)})
    * obs   : tam-2-sensor (sifir ground-truth sizintisi -> Aktor + GRU)
    * state : state_truth  (tam harita + 5 sensor bayragi -> YALNIZCA egitimde Kritik)
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np

from bvr_pilots.picture import Picture
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput
from otopilot_agent.agent_pilots import AgentPilot
from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NVEC, THROTTLE_COUNT, build_actions
from otopilot_agent.env.config import AgentConfig
from otopilot_agent.env.observation import ObservationState, build_observation, observation_size
from otopilot_agent.env.observation_sensor import (
    SensorObservationState,
    build_sensor_observation,
    build_truth_packet,
    build_truth_state,
    sensor_observation_size,
    truth_state_size,
)
from otopilot_agent.env.reward import REWARD_PARTS, V5RewardConfig, compute_step_reward, picture_energy_potential
from otopilot_agent.eval.model_controller import V5ModelController
from otopilot_agent.env.scenarios import (
    ALTITUDE_2D_M,
    AMMO_COUNT,
    CPP_PRESETS,
    DECISION_TICKS,
    DURATION_S,
    FIRE_CONFIRM_STEPS,
    FIRE_COOLDOWN_S,
    build_scenario,
    classify_outcome,
    count_shots,
    is_both_winchester,
    make_cpp_controller,
    sample_train_geometry,
)
from simulator.session import Session

STRAIGHT_INDEX = 4


class _ExternalBlueController(Controller):
    """V5CombatEnv'in sectigi AgentPilot eylemini her tick sim'e iletir."""

    wants_all_packets = False
    decision_every_ticks = 1

    def __init__(self, agent_pilot: AgentPilot, ammo: int = AMMO_COUNT, dead_reckon_max_s: float = 30.0):
        self.aircraft_ids = ("blue",)
        self.agent_pilot = agent_pilot
        self.ammo = ammo
        self.dead_reckon_max_s = dead_reckon_max_s
        self.picture: Picture | None = None

    def start(self, hello, packets):
        aircraft_types = {a["id"]: a["type"] for a in hello["aircraft"]}
        self.picture = Picture(self.ammo, aircraft_types, dead_reckon_max_s=self.dead_reckon_max_s)
        self.picture.update(packets["blue"], 0.0)
        return {"blue": ControllerInfo(name="ajan_rl", kind="rl", version="6.0", decision_every_ticks=1)}

    def decide(self, tick, time_s, packets):
        self.picture.update(packets["blue"], time_s)
        self.agent_pilot.on_step(self.picture)
        decision = self.agent_pilot.decide(self.picture)
        flight = {k: v for k, v in decision.command.to_sim("blue").items() if k != "id"}
        launch = [{"target_id": decision.fire_target_id}] if decision.fire_target_id else []
        return {"blue": ControllerOutput(flight=flight, launch=launch)}

    def finish(self, tick, outcome):
        pass


class V5CombatEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        iosm_dir: str | Path | None = None,
        self_play_dir: str | Path | None = None,
        pfsp_stats_file: str | Path | None = None,
        self_play_share: float = 0.20,
        iosm_share: float = 0.35,
        cpp_share: float = 0.45,
        red_cpp_jitter: float = 0.08,
        reward_cfg: V5RewardConfig = V5RewardConfig(),
        duration_s: float = DURATION_S,
        seed: int = 0,
        config: AgentConfig | None = None,
    ):
        super().__init__()
        if config is not None:
            self.sensors = bool(config.ortam.gercekci_sensorler)
            self.sensor_config = config.sensorler.to_sim_world_dict() if self.sensors else None
            self.dead_reckon_max_s = float(config.sensorler.radar_kaybi_ongoru_siniri_sn)
            self.asymmetric_critic = bool(self.sensors and config.ag_mimarisi.asimetrik_kritik)
            self.range_nm = config.ortam.baslangic_menzili_nm
            self.altitude_m = float(config.ortam.sabit_irtifa_m)
            self.ammo = int(config.ortam.fuze_adedi)
            self.decision_ticks = config.ortam.decision_ticks
            self.fire_cooldown_s = float(config.ortam.atis_bekleme_sn)
            self.fire_confirm_steps = int(config.ortam.atis_onay_adimi)
            self.duration_s = float(config.ortam.azami_ucus_suresi_sn)
            self.reward_cfg = config.odul
            self.cpp_share = float(config.rakipler.gercek_cpp_orani)
            self.iosm_share = float(config.rakipler.sensorlu_iosm_orani)
            self.self_play_share = float(config.rakipler.sensorlu_self_play_orani)
            self.red_cpp_jitter = float(config.rakipler.cpp_esik_gurultusu_jitter)
        else:
            self.sensors = False
            self.sensor_config = None
            self.dead_reckon_max_s = 30.0
            self.asymmetric_critic = False
            self.range_nm = (50.0, 90.0)
            self.altitude_m = ALTITUDE_2D_M
            self.ammo = AMMO_COUNT
            self.decision_ticks = DECISION_TICKS
            self.fire_cooldown_s = FIRE_COOLDOWN_S
            self.fire_confirm_steps = FIRE_CONFIRM_STEPS
            self.duration_s = float(duration_s)
            self.reward_cfg = reward_cfg
            self.cpp_share = float(cpp_share)
            self.iosm_share = float(iosm_share)
            self.self_play_share = float(self_play_share)
            self.red_cpp_jitter = float(red_cpp_jitter)

        if self.asymmetric_critic:
            self.observation_space = gym.spaces.Dict(
                {
                    "obs": gym.spaces.Box(-np.inf, np.inf, shape=(sensor_observation_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32),
                    "state": gym.spaces.Box(-np.inf, np.inf, shape=(truth_state_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32),
                }
            )
        elif self.sensors:
            self.observation_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(sensor_observation_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32
            )
        else:
            self.observation_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(observation_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32
            )
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

        self.iosm_dir = Path(iosm_dir) if iosm_dir else None
        self.self_play_dir = Path(self_play_dir) if self_play_dir else None
        self.pfsp_stats_file = Path(pfsp_stats_file) if pfsp_stats_file else None

        self.rng = random.Random(seed)
        self.episode_counter = 0

        self.session: Session | None = None
        self.blue_ctrl: _ExternalBlueController | None = None
        self.agent_pilot: AgentPilot | None = None
        self.truth_picture: Picture | None = None
        self.obs_state = ObservationState()
        self.sensor_obs_state = SensorObservationState()
        self.phi = 0.0
        self.last_turn = STRAIGHT_INDEX
        self.last_thr = THROTTLE_COUNT - 1
        self.enemy_tag = ""
        self.ep_reward_parts = {k: 0.0 for k in REWARD_PARTS}
        self.pitbull_slots: set[int] = set()
        self.action_counter: Counter[int] = Counter()

    def _pfsp_weights(self, candidates: list[str]) -> list[float]:
        """PFSP: henuz yenilememis zor rakiplere daha yuksek agirlik verir."""
        win_rates = {}
        if self.pfsp_stats_file and self.pfsp_stats_file.is_file():
            try:
                win_rates = json.loads(self.pfsp_stats_file.read_text(encoding="utf-8"))
            except Exception:
                win_rates = {}
        weights = []
        for tag in candidates:
            wr = float(win_rates.get(tag, 0.5))
            weights.append(((1.0 - max(0.0, min(wr, 1.0))) ** 1.5) + 0.15)
        return weights

    def _sample_opponent(self) -> tuple[Controller, str]:
        sp_models = sorted(self.self_play_dir.glob("*.zip")) if (self.self_play_dir and self.self_play_dir.is_dir()) else []
        iosm_models = sorted(self.iosm_dir.glob("*_ep*.zip")) if (self.iosm_dir and self.iosm_dir.is_dir()) else []

        w_sp = self.self_play_share if sp_models else 0.0
        w_io = self.iosm_share if iosm_models else 0.0
        w_cpp = self.cpp_share
        total = w_sp + w_io + w_cpp
        r = self.rng.random() * total

        if r < w_sp:
            tags = [f"sp:{p.stem}" for p in sp_models]
            chosen = self.rng.choices(sp_models, weights=self._pfsp_weights(tags), k=1)[0]
            det = self.rng.random() < 0.5
            return V5ModelController("red", chosen, deterministic=det, dead_reckon_max_s=self.dead_reckon_max_s), f"sp:{chosen.stem}"

        if r < w_sp + w_io:
            tags = [f"iosm:{p.stem}" for p in iosm_models]
            chosen = self.rng.choices(iosm_models, weights=self._pfsp_weights(tags), k=1)[0]
            det = self.rng.random() < 0.5
            return V5ModelController("red", chosen, deterministic=det, dead_reckon_max_s=self.dead_reckon_max_s), f"iosm:{chosen.stem}"

        preset = self.rng.choice(CPP_PRESETS)
        seed_r = self.rng.randint(1, 2_000_000)
        return make_cpp_controller("red", preset=preset, is_2d=True, seed=seed_r, jitter_pct=self.red_cpp_jitter), f"cpp:{preset}"

    def _build_obs(self):
        pic = self.blue_ctrl.picture
        time_s = self.session.time_s
        can_fire_now = self.agent_pilot.can_fire_now(pic)
        time_frac = min(time_s / max(self.duration_s, 1.0), 1.0)
        cd_frac = min(self.agent_pilot.cooldown_remaining_s(time_s) / max(self.fire_cooldown_s, 1.0), 1.0)
        confirm_frac = min(self.agent_pilot.fire_request_streak / max(self.fire_confirm_steps, 1), 1.0)

        if not self.sensors:
            return build_observation(
                pic,
                last_action=self.last_turn,
                action_count=ACTION_COUNT,
                time_fraction=time_frac,
                cooldown_fraction=cd_frac,
                can_fire_now=can_fire_now,
                fire_confirm_fraction=confirm_frac,
                last_throttle=self.last_thr,
                throttle_count=THROTTLE_COUNT,
                obs_state=self.obs_state,
            )

        sensor_obs = build_sensor_observation(
            pic,
            last_action=self.last_turn,
            action_count=ACTION_COUNT,
            time_fraction=time_frac,
            cooldown_fraction=cd_frac,
            can_fire_now=can_fire_now,
            fire_confirm_fraction=confirm_frac,
            last_throttle=self.last_thr,
            throttle_count=THROTTLE_COUNT,
            obs_state=self.sensor_obs_state,
        )
        if not self.asymmetric_critic:
            return sensor_obs

        truth_pkt = build_truth_packet(self.session.packets["blue"], self.session.packets["red"])
        self.truth_picture.update(truth_pkt, time_s)
        truth_state = build_truth_state(
            self.truth_picture,
            sensor_obs,
            last_action=self.last_turn,
            action_count=ACTION_COUNT,
            time_fraction=time_frac,
            cooldown_fraction=cd_frac,
            can_fire_now=can_fire_now,
            fire_confirm_fraction=confirm_frac,
            last_throttle=self.last_thr,
            throttle_count=THROTTLE_COUNT,
            truth_obs_state=self.obs_state,
        )
        return {"obs": sensor_obs, "state": truth_state}

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng.seed(seed)
        if self.session is not None:
            self.session.finish()
            self.session = None

        self.episode_counter += 1
        spec = sample_train_geometry(self.rng, range_nm=self.range_nm)
        sc = build_scenario(
            spec,
            duration_s=self.duration_s,
            ammo=self.ammo,
            sensors=self.sensors,
            sensor_config=self.sensor_config,
            altitude_m=self.altitude_m,
        )

        self.agent_pilot = AgentPilot(build_actions(), fire_cooldown_s=self.fire_cooldown_s, fire_confirm_steps=self.fire_confirm_steps)
        self.blue_ctrl = _ExternalBlueController(self.agent_pilot, ammo=self.ammo, dead_reckon_max_s=self.dead_reckon_max_s)
        red_ctrl, self.enemy_tag = self._sample_opponent()

        self.session = Session(sc, {"blue": self.blue_ctrl, "red": red_ctrl}, recorder=None)
        self.session.start()
        self.obs_state.reset()
        self.sensor_obs_state.reset()

        if self.asymmetric_critic:
            aircraft_types = {a["id"]: a["type"] for a in self.session.simulation.hello()["aircraft"]}
            self.truth_picture = Picture(self.ammo, aircraft_types)
            self.truth_picture.update(build_truth_packet(self.session.packets["blue"], self.session.packets["red"]), 0.0)
            self.obs_state.update(self.truth_picture)
            self.sensor_obs_state.update(self.blue_ctrl.picture)
        elif self.sensors:
            self.sensor_obs_state.update(self.blue_ctrl.picture)
        else:
            self.obs_state.update(self.blue_ctrl.picture)

        self.phi = picture_energy_potential(self.blue_ctrl.picture, self.reward_cfg)
        self.last_turn = STRAIGHT_INDEX
        self.last_thr = THROTTLE_COUNT - 1
        self.ep_reward_parts = {k: 0.0 for k in REWARD_PARTS}
        self.pitbull_slots.clear()
        self.action_counter.clear()

        return self._build_obs(), {"enemy": self.enemy_tag}

    def step(self, action):
        turn_idx, thr_idx, fire_idx = int(action[0]), int(action[1]), int(action[2])
        if not self.agent_pilot.can_fire_now(self.blue_ctrl.picture):
            fire_idx = 0

        prev_side = -1 if self.last_turn < STRAIGHT_INDEX else (1 if self.last_turn > STRAIGHT_INDEX else 0)
        curr_side = -1 if turn_idx < STRAIGHT_INDEX else (1 if turn_idx > STRAIGHT_INDEX else 0)
        is_reversal = prev_side != 0 and curr_side != 0 and prev_side != curr_side

        self.agent_pilot.select(turn_idx, thr_idx, fire_idx)
        self.last_turn = turn_idx
        self.last_thr = thr_idx
        self.action_counter[turn_idx] += 1

        new_pitbulls = 0
        for _ in range(self.decision_ticks):
            if self.session.is_over:
                break
            self.session.step()
            for m in self.blue_ctrl.picture.own_missiles:
                if m.is_pitbull and m.slot not in self.pitbull_slots:
                    self.pitbull_slots.add(m.slot)
                    new_pitbulls += 1

        self.blue_ctrl.picture.update(self.session.packets["blue"], self.session.time_s)
        self.agent_pilot.on_step(self.blue_ctrl.picture)
        for m in self.blue_ctrl.picture.own_missiles:
            if m.is_pitbull and m.slot not in self.pitbull_slots:
                self.pitbull_slots.add(m.slot)
                new_pitbulls += 1

        b_hp = float(self.session.packets["blue"]["own"]["health"])
        r_hp = float(self.session.packets["red"]["own"]["health"])
        is_agent_down = b_hp <= 0.0
        is_enemy_down = r_hp <= 0.0
        is_over = self.session.is_over or is_both_winchester(self.session.packets)

        parts, self.phi = compute_step_reward(
            phi_before=self.phi,
            picture_after=self.blue_ctrl.picture,
            is_agent_down=is_agent_down,
            is_enemy_down=is_enemy_down,
            is_episode_over=is_over,
            new_pitbull_count=new_pitbulls,
            is_turn_reversal=is_reversal,
            cfg=self.reward_cfg,
        )
        for k, v in parts.items():
            self.ep_reward_parts[k] += v
        step_rew = float(sum(parts.values()))

        terminated = bool(is_over)
        truncated = False
        obs = self._build_obs()
        info = {}

        if is_over:
            outcome = classify_outcome(b_hp, r_hp)
            shots = count_shots(self.session.packets["blue"])
            tot_a = max(1, sum(self.action_counter.values()))
            info["v5_episode"] = {
                "outcome": outcome,
                "enemy": self.enemy_tag,
                "shots": shots,
                "time_s": float(self.session.time_s),
                "total_reward": float(sum(self.ep_reward_parts.values())),
                "reward_parts": dict(self.ep_reward_parts),
                "straight_pct": 100.0 * self.action_counter[STRAIGHT_INDEX] / tot_a,
                "left_pct": 100.0 * sum(self.action_counter[i] for i in range(0, STRAIGHT_INDEX)) / tot_a,
                "right_pct": 100.0 * sum(self.action_counter[i] for i in range(STRAIGHT_INDEX + 1, ACTION_COUNT)) / tot_a,
            }

        return obs, step_rew, terminated, truncated, info

    def close(self):
        if self.session is not None:
            self.session.finish()
            self.session = None
