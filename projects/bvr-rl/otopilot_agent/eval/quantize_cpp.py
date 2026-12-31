"""Asama 0 — Kuantize C++ Sarmalayici ve 60 Maclik Nicemleme Dogrulama Kapisi.

MultiPilotBridge (heading_deg, throttle, g_limit, launch) ciktisini ajan_v5.0'in
[9 turns (4g..1.5g, duz) x 3 itki (0.10/0.30/0.50) x 2 ates] + 2.0 s karar adimi + 2-adim atis onayi
uzayina haritalar. Ayni sinif hem Asama 0 testinde hem Asama 1 BC veri toplamada kullanilir.

Kullanim (workspace-sade klasorunden):
    .venv/Scripts/python.exe projects/bvr-rl/otopilot_agent/eval/quantize_cpp.py --workers 6
"""
from __future__ import annotations

import argparse
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from bvr_pilots.picture import Picture
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput, read_command
from bvr_protocol.message import Message
from otopilot_agent.agent_pilots import AgentPilot
from otopilot_agent.env.actions import (
    ACTION_COUNT,
    ACTION_NAMES,
    FIRE_INDEX,
    THROTTLE_COUNT,
    THROTTLE_VALUES,
    TURN_G_LIMITS,
    build_actions,
)
from otopilot_agent.env.observation import ObservationState, build_observation
from otopilot_agent.env.observation_sensor import SensorObservationState, build_sensor_observation
from otopilot_agent.env.scenarios import (
    AMMO_COUNT,
    CPP_PRESETS,
    DECISION_TICKS,
    DURATION_S,
    EXAM_GEOMETRIES_10,
    FIRE_CONFIRM_STEPS,
    FIRE_COOLDOWN_S,
    build_scenario,
    classify_outcome,
    count_shots,
    make_cpp_bridge,
    make_cpp_controller,
)
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.session import PROTOCOL_VERSION, Session

GRAVITY_MPS2 = 9.80665
DECISION_DT_S = DECISION_TICKS / 12.0   # 2.0 s
STRAIGHT_INDEX = len(TURN_G_LIMITS)     # 4 ("duz")


def _wrap_180(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def quantize_heading_to_turn(
    target_heading_deg: float,
    own_heading_deg: float,
    tas_mps: float,
    g_limit: float | None = None,
    dt_s: float = DECISION_DT_S,
) -> int:
    """C++ hedef yonunu [0..8] (sol 4/3/2/1.5g, duz, sag 1.5/2/3/4g) eylemine en yakin 2 s donusle esler."""
    err_deg = _wrap_180(target_heading_deg - own_heading_deg)
    speed = max(float(tas_mps), 100.0)
    max_g = float(g_limit) if (g_limit is not None and g_limit > 1.0) else 4.0

    # Aday (eylem_indeksi, 2 saniyede donecegi isaretli aci)
    candidates: list[tuple[int, float]] = [(STRAIGHT_INDEX, 0.0)]
    for idx_left, g_val in enumerate(TURN_G_LIMITS):
        if g_val > max_g + 0.35:
            continue
        omega_rad_s = GRAVITY_MPS2 * math.sqrt(max(g_val * g_val - 1.0, 0.0)) / speed
        turn_deg = math.degrees(omega_rad_s * dt_s)
        candidates.append((idx_left, -turn_deg))                      # sol (0..3)
        idx_right = ACTION_COUNT - 1 - idx_left                       # sag (8..5)
        candidates.append((idx_right, +turn_deg))

    best_idx = STRAIGHT_INDEX
    best_err = abs(err_deg)
    for act_idx, signed_turn in candidates:
        diff = abs(err_deg - signed_turn)
        if diff < best_err:
            best_err = diff
            best_idx = act_idx
    return best_idx


def quantize_throttle(throttle_norm: float) -> int:
    """0..0.50 -> [0: 0.10, 1: 0.30, 2: 0.50] en yakin kademe."""
    t = max(0.0, min(float(throttle_norm), 0.50))
    return min(range(THROTTLE_COUNT), key=lambda i: abs(THROTTLE_VALUES[i] - t))


class QuantizedCppController(Controller):
    """C++ multi-pilot'u 2.0 s karar adimi + [9 turns x 3 itki x 2 ates] + 2-adim atis onayiyla ucurur.
    collect_transitions=True iken BC egitimi icin (obs, action, can_fire) listesi biriktirir."""

    wants_all_packets = True
    decision_every_ticks = 1

    def __init__(
        self,
        aircraft_id: str,
        preset: str = "standart_skate",
        is_2d: bool = True,
        seed: int = 0,
        jitter_pct: float = 0.0,
        decision_ticks: int = DECISION_TICKS,
        fire_cooldown_s: float = FIRE_COOLDOWN_S,
        fire_confirm_steps: int = FIRE_CONFIRM_STEPS,
        dart_noise_prob: float = 0.0,
        dart_seed: int = 0,
        collect_transitions: bool = False,
        duration_s: float = DURATION_S,
        sensors: bool = False,
        dead_reckon_max_s: float = 30.0,
    ):
        self.aircraft_ids = (aircraft_id,)
        self.preset = preset
        self.decision_ticks = decision_ticks
        self.fire_cooldown_s = fire_cooldown_s
        self.fire_confirm_steps = fire_confirm_steps
        self.dart_noise_prob = dart_noise_prob
        self.dart_rng = np.random.default_rng(dart_seed)
        self.collect_transitions = collect_transitions
        self.duration_s = duration_s
        self.sensors = bool(sensors)
        self.dead_reckon_max_s = float(dead_reckon_max_s)

        self.bridge = make_cpp_bridge(preset=preset, is_2d=is_2d, seed=seed, jitter_pct=jitter_pct)
        self.agent_pilot = AgentPilot(build_actions(), fire_cooldown_s=fire_cooldown_s, fire_confirm_steps=fire_confirm_steps)
        self.picture: Picture | None = None
        self.obs_state = ObservationState()
        self.sensor_obs_state = SensorObservationState()

        self.last_turn_action = STRAIGHT_INDEX
        self.last_throttle_action = THROTTLE_COUNT - 1
        self.fire_latch_steps = 0
        self.transitions: list[tuple[np.ndarray, np.ndarray, bool]] = []
        self.action_counter: Counter[int] = Counter()
        self.throttle_counter: Counter[int] = Counter()

    def start(self, hello, packets):
        aid = self.aircraft_ids[0]
        self.bridge.start(Message("hello", 0, dict(hello, available=[aid])), aid)
        aircraft_types = {a["id"]: a["type"] for a in hello["aircraft"]}
        self.picture = Picture(AMMO_COUNT, aircraft_types, dead_reckon_max_s=self.dead_reckon_max_s)
        self.picture.update(packets[aid], 0.0)
        self.obs_state.reset()
        self.sensor_obs_state.reset()
        if self.sensors:
            self.sensor_obs_state.update(self.picture)
        else:
            self.obs_state.update(self.picture)
        return {
            aid: ControllerInfo(
                name=f"quantized_{self.preset}",
                kind="python",
                version="v5.0",
                decision_every_ticks=1,
            )
        }

    def decide(self, tick, time_s, packets):
        aid = self.aircraft_ids[0]
        self.picture.update(packets[aid], time_s)
        self.agent_pilot.on_step(self.picture)

        # 1. C++'i her tick ilerlet ki ic FSM ve zamanlayicilari %100 senkron kalsin
        cmd_msg = self.bridge.step(Message("state", tick, dict(time_s=time_s, aircraft=packets)))
        cpp_out = read_command(cmd_msg.data, (aid,))[aid]
        if cpp_out.launch:
            self.fire_latch_steps = max(self.fire_latch_steps, self.fire_confirm_steps)

        # 2. Yalniz her 24 tick'te (2.0 s) ajan_v5.0 eylemi sec
        if tick % self.decision_ticks == 0:
            can_fire_now = self.agent_pilot.can_fire_now(self.picture)
            own_kin = packets[aid]["own"]["kinematics"]
            turn_idx = quantize_heading_to_turn(
                target_heading_deg=float(cpp_out.flight["heading_deg"]),
                own_heading_deg=float(own_kin["yaw_deg"]),
                tas_mps=float(own_kin["tas_mps"]),
                g_limit=cpp_out.flight.get("g_limit"),
            )
            thr_idx = quantize_throttle(float(cpp_out.flight["throttle"]))
            if can_fire_now and self.fire_latch_steps > 0:
                fire_idx = FIRE_INDEX
                self.fire_latch_steps -= 1
            else:
                fire_idx = 0
                if not can_fire_now:
                    self.fire_latch_steps = 0

            # BC veri toplama: temiz ogretmen etiketi (DART gurultusu YALNIZ uygulanan eyleme gider!)
            if self.collect_transitions:
                time_frac = min(time_s / max(self.duration_s, 1.0), 1.0)
                cd_frac = min(self.agent_pilot.cooldown_remaining_s(time_s) / max(self.fire_cooldown_s, 1.0), 1.0)
                confirm_frac = min(self.agent_pilot.fire_request_streak / max(self.fire_confirm_steps, 1), 1.0)
                if self.sensors:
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
                label = np.array([turn_idx, thr_idx, fire_idx], dtype=np.int64)
                self.transitions.append((obs, label, bool(can_fire_now)))
            else:
                if self.sensors:
                    self.sensor_obs_state.update(self.picture)
                else:
                    self.obs_state.update(self.picture)

            # DART: cok kucuk olasılıkla bir adimlik komsu donus gurultusu (yalnizca BC veri toplarken)
            exec_turn, exec_thr, exec_fire = turn_idx, thr_idx, fire_idx
            if self.dart_noise_prob > 0.0 and self.dart_rng.random() < self.dart_noise_prob:
                delta = int(self.dart_rng.choice([-1, 1]))
                exec_turn = max(0, min(ACTION_COUNT - 1, turn_idx + delta))

            self.agent_pilot.select(exec_turn, exec_thr, exec_fire)
            self.last_turn_action = exec_turn
            self.last_throttle_action = exec_thr
            self.action_counter[exec_turn] += 1
            self.throttle_counter[exec_thr] += 1

        # 3. Secili AgentPilot eylemini uygula (TurnStep + gaz + 2-adim onayli atis)
        decision = self.agent_pilot.decide(self.picture)
        flight = {key: value for key, value in decision.command.to_sim(aid).items() if key != "id"}
        launch = [{"target_id": decision.fire_target_id}] if decision.fire_target_id else []
        return {aid: ControllerOutput(flight=flight, launch=launch)}

    def finish(self, tick, outcome):
        self.bridge.close()


def _run_exam_match(args):
    blue_preset, red_preset, geom_idx, record_dir_str = args
    spec = EXAM_GEOMETRIES_10[geom_idx]
    sc = build_scenario(spec)
    ctrl_b = QuantizedCppController("blue", preset=blue_preset, is_2d=True, seed=100 + geom_idx, jitter_pct=0.0)
    ctrl_r = make_cpp_controller("red", preset=red_preset, is_2d=True, seed=200 + geom_idx, jitter_pct=0.0)

    def _run(recorder):
        session = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=recorder)
        session.start()
        while not session.is_over:
            session.step()
        b_hp = float(session.packets["blue"]["own"]["health"])
        r_hp = float(session.packets["red"]["own"]["health"])
        b_shots = count_shots(session.packets["blue"])
        r_shots = count_shots(session.packets["red"])
        t_end = session.time_s
        session.finish()
        return b_hp, r_hp, b_shots, r_shots, t_end

    if record_dir_str and geom_idx == 0:
        rec_base = Path(record_dir_str)
        rec_base.mkdir(parents=True, exist_ok=True)
        with Recorder(rec_base, scenario=sc, name=f"q_{blue_preset}_vs_{red_preset}_{spec.tag}", protocol=PROTOCOL_VERSION) as rec:
            b_hp, r_hp, b_shots, r_shots, t_end = _run(rec)
    else:
        b_hp, r_hp, b_shots, r_shots, t_end = _run(None)

    outcome = classify_outcome(b_hp, r_hp)

    total_acts = max(1, sum(ctrl_b.action_counter.values()))
    straight_pct = 100.0 * ctrl_b.action_counter[STRAIGHT_INDEX] / total_acts
    left_pct = 100.0 * sum(ctrl_b.action_counter[i] for i in range(0, STRAIGHT_INDEX)) / total_acts
    right_pct = 100.0 * sum(ctrl_b.action_counter[i] for i in range(STRAIGHT_INDEX + 1, ACTION_COUNT)) / total_acts
    return {
        "red": red_preset,
        "geom": spec.tag,
        "outcome": outcome,
        "b_shots": b_shots,
        "r_shots": r_shots,
        "time_s": t_end,
        "straight_pct": straight_pct,
        "left_pct": left_pct,
        "right_pct": right_pct,
    }


def main():
    parser = argparse.ArgumentParser(description="Asama 0: Kuantize C++ 60 maclik nicemleme kapisi.")
    parser.add_argument("--preset", default="standart_skate", choices=CPP_PRESETS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--record", action="store_true", help="Her rakipten ilk maci recordings/asama0_nicemleme altina kaydet.")
    args = parser.parse_args()

    record_dir = str(Path(RECORDINGS_DIRECTORY) / "ajan_v5" / f"00_asama0_nicemleme_{args.preset}") if args.record else ""
    tasks = [(args.preset, red, gi, record_dir) for red in CPP_PRESETS for gi in range(len(EXAM_GEOMETRIES_10))]
    t0 = time.time()
    print(f"Asama 0 Nicemleme Kapisi: Kuantize {args.preset} vs 6 C++ ({len(tasks)} mac, 10 km, 2D)", flush=True)

    by_red = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_exam_match, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            by_red[res["red"]].append(res)
            done += 1
            if done % 12 == 0 or done == len(tasks):
                print(f"  [{done:2d}/{len(tasks)}] tamamlandi ({time.time() - t0:.1f}s)", flush=True)

    print(f"\n=== ASAMA 0 SONUC: Kuantize {args.preset} (turns 4g, 2.0s, 2-adim ates) ===")
    header = f"{'Rakip (Gercek C++)':<18} | {'Mac':>3} | {'Dus%':>5} | {'Olm%':>5} | {'Tak%':>5} | {'Ber%':>5} | {'Atis':>4} | {'Duz%':>5} | {'Sol/Sag%':>10}"
    print(header)
    print("-" * len(header))
    all_rows = []
    for red in CPP_PRESETS:
        rows = by_red[red]
        all_rows.extend(rows)
        n = len(rows)
        w = 100.0 * sum(r["outcome"] == "win" for r in rows) / n
        l = 100.0 * sum(r["outcome"] == "loss" for r in rows) / n
        t = 100.0 * sum(r["outcome"] == "trade" for r in rows) / n
        d = 100.0 * sum(r["outcome"] == "draw" for r in rows) / n
        sh = sum(r["b_shots"] for r in rows) / n
        st = sum(r["straight_pct"] for r in rows) / n
        lf = sum(r["left_pct"] for r in rows) / n
        rg = sum(r["right_pct"] for r in rows) / n
        print(f"{red:<18} | {n:3d} | {w:5.1f} | {l:5.1f} | {t:5.1f} | {d:5.1f} | {sh:4.2f} | {st:5.1f} | {lf:4.1f}/{rg:4.1f}")

    n = len(all_rows)
    w = 100.0 * sum(r["outcome"] == "win" for r in all_rows) / n
    l = 100.0 * sum(r["outcome"] == "loss" for r in all_rows) / n
    t = 100.0 * sum(r["outcome"] == "trade" for r in all_rows) / n
    d = 100.0 * sum(r["outcome"] == "draw" for r in all_rows) / n
    sh = sum(r["b_shots"] for r in all_rows) / n
    st = sum(r["straight_pct"] for r in all_rows) / n
    lf = sum(r["left_pct"] for r in all_rows) / n
    rg = sum(r["right_pct"] for r in all_rows) / n
    print("-" * len(header))
    print(f"{'TOPLAM':<18} | {n:3d} | {w:5.1f} | {l:5.1f} | {t:5.1f} | {d:5.1f} | {sh:4.2f} | {st:5.1f} | {lf:4.1f}/{rg:4.1f}")
    if record_dir:
        print(f"\nOrnek BVR-Viewer kayitlari: {record_dir}")


if __name__ == "__main__":
    main()
