"""ajan_v5.0 Gymnasium 1v1 2D (10 km) egitim ortami.
  - Gozlem : tam-1 (129 ham float -> Attention Pooling ile 109)
  - Eylem  : [9 turns (4g..1.5g, duz), 3 itki (0.10/0.30/0.50), 2 ates]
  - Odul   : 1-2-3 + Ozgul Enerji PBRS (H_ref = 17000 m, gamma = 0.995)
  - Rakipler: %45 Gercek 6 C++ (jitter=0.08) + %35 6'li BC-IOSM (18 model) + %20 PFSP Self-Play
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[4]
MULTI_PILOT_PY = WORKSPACE / "projects" / "otopilot_cpp_multi_pilot" / "python"
if str(MULTI_PILOT_PY) not in sys.path:
    sys.path.insert(0, str(MULTI_PILOT_PY))

from bvr_pilots.picture import Picture
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput
from multi_pilot_controller import MultiPilotController
from otopilot_agent.agent_pilots import AgentPilot
from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NVEC, THROTTLE_COUNT, build_actions
from otopilot_agent.env.observation import ObservationState, build_observation, observation_size
from otopilot_agent.env.reward import REWARD_PARTS, V5RewardConfig, compute_step_reward, picture_energy_potential
from otopilot_agent.v5.model_controller import V5ModelController
from otopilot_agent.v5.scenarios import (
    AMMO_COUNT,
    CPP_PRESETS,
    DECISION_TICKS,
    DURATION_S,
    FIRE_CONFIRM_STEPS,
    FIRE_COOLDOWN_S,
    build_scenario,
    is_both_winchester,
    sample_train_geometry,
)
from simulator.session import Session

STRAIGHT_INDEX = 4


class _ExternalBlueController(Controller):
    """V5CombatEnv'in sectigi AgentPilot eylemini her tick sim'e iletir."""

    wants_all_packets = False
    decision_every_ticks = 1

    def __init__(self, agent_pilot: AgentPilot, ammo: int = AMMO_COUNT):
        self.aircraft_ids = ("blue",)
        self.agent_pilot = agent_pilot
        self.ammo = ammo
        self.picture: Picture | None = None

    def start(self, hello, packets):
        aircraft_types = {a["id"]: a["type"] for a in hello["aircraft"]}
        self.picture = Picture(self.ammo, aircraft_types)
        self.picture.update(packets["blue"], 0.0)
        return {"blue": ControllerInfo(name="ajan_v5", kind="rl", version="5.0", decision_every_ticks=1)}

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
    ):
        super().__init__()
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(observation_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

        self.iosm_dir = Path(iosm_dir) if iosm_dir else None
        self.self_play_dir = Path(self_play_dir) if self_play_dir else None
        self.pfsp_stats_file = Path(pfsp_stats_file) if pfsp_stats_file else None
        self.self_play_share = self_play_share
        self.iosm_share = iosm_share
        self.cpp_share = cpp_share
        self.red_cpp_jitter = red_cpp_jitter
        self.reward_cfg = reward_cfg
        self.duration_s = duration_s

        self.rng = random.Random(seed)
        self.episode_counter = 0

        self.session: Session | None = None
        self.blue_ctrl: _ExternalBlueController | None = None
        self.agent_pilot: AgentPilot | None = None
        self.obs_state = ObservationState()
        self.phi = 0.0
        self.last_turn = STRAIGHT_INDEX
        self.last_thr = THROTTLE_COUNT - 1
        self.enemy_tag = ""
        self.ep_reward_parts = {k: 0.0 for k in REWARD_PARTS}
        self.pitbull_slots: set[int] = set()
        self.action_counter: Counter[int] = Counter()

    def _pfsp_weights(self, candidates: list[str]) -> list[float]:
        """PFSP: kazanma orani ~%50 civarindaki (veya henuz yenilememis) rakiplere daha yuksek agirlik."""
        win_rates = {}
        if self.pfsp_stats_file and self.pfsp_stats_file.is_file():
            try:
                win_rates = json.loads(self.pfsp_stats_file.read_text(encoding="utf-8"))
            except Exception:
                win_rates = {}
        weights = []
        for tag in candidates:
            wr = float(win_rates.get(tag, 0.5))
            # f_hard(wr) = (1 - wr)^1.5 + 0.15 -> henuz yenilemeyenlere odaklanir ama hepsi canli kalir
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
            return V5ModelController("red", chosen, deterministic=det), f"sp:{chosen.stem}"

        if r < w_sp + w_io:
            tags = [f"iosm:{p.stem}" for p in iosm_models]
            chosen = self.rng.choices(iosm_models, weights=self._pfsp_weights(tags), k=1)[0]
            det = self.rng.random() < 0.5
            return V5ModelController("red", chosen, deterministic=det), f"iosm:{chosen.stem}"

        preset = self.rng.choice(CPP_PRESETS)
        seed_r = self.rng.randint(1, 2_000_000)
        return MultiPilotController("red", preset=preset, is_2d=True, seed=seed_r, jitter_pct=self.red_cpp_jitter), f"cpp:{preset}"

    def _build_obs(self) -> np.ndarray:
        pic = self.blue_ctrl.picture
        time_s = self.session.time_s
        can_fire_now = self.agent_pilot.can_fire_now(pic)
        return build_observation(
            pic,
            last_action=self.last_turn,
            action_count=ACTION_COUNT,
            time_fraction=min(time_s / max(self.duration_s, 1.0), 1.0),
            cooldown_fraction=min(self.agent_pilot.cooldown_remaining_s(time_s) / max(FIRE_COOLDOWN_S, 1.0), 1.0),
            can_fire_now=can_fire_now,
            fire_confirm_fraction=min(self.agent_pilot.fire_request_streak / max(FIRE_CONFIRM_STEPS, 1), 1.0),
            last_throttle=self.last_thr,
            throttle_count=THROTTLE_COUNT,
            obs_state=self.obs_state,
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng.seed(seed)
        if self.session is not None:
            self.session.finish()
            self.session = None

        self.episode_counter += 1
        spec = sample_train_geometry(self.rng)
        sc = build_scenario(spec, duration_s=self.duration_s, ammo=AMMO_COUNT)

        self.agent_pilot = AgentPilot(build_actions(), fire_cooldown_s=FIRE_COOLDOWN_S, fire_confirm_steps=FIRE_CONFIRM_STEPS)
        self.blue_ctrl = _ExternalBlueController(self.agent_pilot, ammo=AMMO_COUNT)
        red_ctrl, self.enemy_tag = self._sample_opponent()

        self.session = Session(sc, {"blue": self.blue_ctrl, "red": red_ctrl}, recorder=None)
        self.session.start()
        self.obs_state.reset()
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
        is_reversal = (prev_side != 0 and curr_side != 0 and prev_side != curr_side)

        self.agent_pilot.select(turn_idx, thr_idx, fire_idx)
        self.last_turn = turn_idx
        self.last_thr = thr_idx
        self.action_counter[turn_idx] += 1

        new_pitbulls = 0
        for _ in range(DECISION_TICKS):
            if self.session.is_over:
                break
            self.session.step()
            for m in self.blue_ctrl.picture.own_missiles:
                if m.is_pitbull and m.slot not in self.pitbull_slots:
                    self.pitbull_slots.add(m.slot)
                    new_pitbulls += 1

        # Son tick paketini Picture'a tazele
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

        # 600s sonu gercek sonlu-ufuk bitisidir ve no_kill (-0.20) terminal odulu verir.
        # truncated=True donulurse SB3 PPO -0.20 ustune gamma*V(s_T) bootstrap ekleyip V(s_600) -> -40'a kacar!
        # PBRS phi_after ise reward.py icinde yalniz vurma/vurulmada sifirlanmaya devam eder.
        terminated = bool(is_over)
        truncated = False
        obs = self._build_obs()
        info = {}

        if is_over:
            outcome = "win" if (is_enemy_down and not is_agent_down) else (
                "trade" if (is_enemy_down and is_agent_down) else ("loss" if is_agent_down else "draw")
            )
            shots = sum(1 for w in self.session.packets["blue"]["weapons"] if w["state"] != "ready")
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
