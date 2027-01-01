r"""ajan_v5 Standart Degerlendirme Karnesi:
  - Ana Sinav    : 60 mac (6 gercek C++ pilotu x 10 sabit 10 km geometri, jitter=0)
  - Ilerleme     : 30 mac (6 IOSM-Orta BC rakibi x 5 sabit 10 km geometri, --iosm-dir verilirse)
  - Kayit        : --record ile her C++ rakibinden 2 geometri (50nm_headon + 75nm_cross_r)
                   insight.py aciklamali BVR-Viewer kaydi olarak recordings/ajan_v5/ altina
  - Cikti        : karne.txt + karne.json (odul kalemleri, manevra/itki paylari, fuze/Mach telemetrisi, tekil ucuslar)

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\eval.py `
      --model ajanlar\ajan_v5\models\bc_init.zip `
      --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12 --record
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from bvr_pilots import engagement
from bvr_pilots.controller import engagement_annotations
from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NAMES, THROTTLE_COUNT, THROTTLE_NAMES
from otopilot_agent.env.config import AgentConfig, SensorSettings, load_agent_config
from otopilot_agent.env.reward import REWARD_PARTS, V5RewardConfig, compute_step_reward, picture_energy_potential
from otopilot_agent.env.scenarios import (
    CPP_PRESETS,
    DECISION_TICKS,
    build_scenario,
    classify_outcome,
    count_shots,
    exam_geometries,
    is_both_winchester,
    make_cpp_controller,
)
from otopilot_agent.eval.model_controller import STRAIGHT_INDEX, V5ModelController, is_recurrent_model
from otopilot_agent.eval.xray import DEFAULT_BC_MODEL, compute_model_xray
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.session import PROTOCOL_VERSION, Session

# Kayit alinacak temsili geometriler: 0=50nm_headon (kafa-kafaya), 7=75nm_cross_r (uzun mesafe sag capraz)
RECORD_GEOM_INDICES = (0, 7)


class _MatchTelemetry:
    """Tek bir sinav maci boyunca fuze, enerji ve odul kalemlerini toplar."""

    def __init__(self, reward_cfg: V5RewardConfig):
        self.cfg = reward_cfg
        self.total_reward = 0.0
        self.reward_parts = {k: 0.0 for k in REWARD_PARTS}
        self.b_launch_slots: list[int] = []
        self.b_launch_times: list[float] = []
        self.b_launch_ratios: list[float] = []
        self.b_inside_nez = 0
        self.b_pitbull_slots: set[int] = set()
        self.b_hit_slots: set[int] = set()
        self.b_dl_lost_slots: set[int] = set()
        self.seen_b_slots: set[int] = set()
        self.r_hits = 0
        self.mach_samples: list[float] = []
        self.low_energy_steps = 0
        self._prev_pitbull_count = 0
        self.last_step_parts: dict[str, float] = {}

    def on_tick_events(self, events) -> None:
        for ev in events:
            et, ag, slot = ev.get("type", ""), ev.get("agent", ""), ev.get("slot")
            if et == "missile_pitbull" and ag == "blue" and slot is not None:
                self.b_pitbull_slots.add(int(slot))
            elif et == "missile_hit":
                if ag == "blue" and slot is not None:
                    self.b_hit_slots.add(int(slot))
                elif ag == "red":
                    self.r_hits += 1

    def on_decision(self, pic, time_s: float, packets: dict, phi: float, is_over: bool) -> tuple[float, bool]:
        if pic is not None and pic.own is not None:
            mach = float(pic.own.mach)
            self.mach_samples.append(mach)
            if mach < self.cfg.low_mach_threshold:
                self.low_energy_steps += 1
            for m in pic.own_missiles:
                if m.state in ("in_flight", "ended") and m.slot not in self.seen_b_slots:
                    self.seen_b_slots.add(m.slot)
                    self.b_launch_slots.append(m.slot)
                    self.b_launch_times.append(time_s)
                    if pic.enemy is not None:
                        rmax = max(engagement.wez_max_nm(pic.own, pic.enemy), 1e-3)
                        nez = max(engagement.nez_nm(pic.enemy, pic.own), 1e-3)
                        self.b_launch_ratios.append(float(pic.range_3d_nm) / rmax)
                        if float(pic.range_3d_nm) <= nez:
                            self.b_inside_nez += 1
                if m.state == "in_flight":
                    if m.is_pitbull:
                        self.b_pitbull_slots.add(m.slot)
                    elif m.guidance_mode == "inertial" and m.slot not in self.b_pitbull_slots:
                        self.b_dl_lost_slots.add(m.slot)

        b_hp = float(packets["blue"]["own"]["health"])
        r_hp = float(packets["red"]["own"]["health"])
        winchester = is_both_winchester(packets)
        new_pit = len(self.b_pitbull_slots) - self._prev_pitbull_count
        self._prev_pitbull_count = len(self.b_pitbull_slots)
        parts, next_phi = compute_step_reward(
            phi_before=phi,
            picture_after=pic,
            is_agent_down=(b_hp <= 0.0),
            is_enemy_down=(r_hp <= 0.0),
            is_episode_over=(is_over or winchester),
            new_pitbull_count=new_pit,
            cfg=self.cfg,
        )
        for k, v in parts.items():
            self.reward_parts[k] = self.reward_parts.get(k, 0.0) + float(v)
        self.total_reward += sum(parts.values())
        self.last_step_parts = parts
        return next_phi, winchester


def _rename_recording(record_dir: Path, src_name: str, opp_label: str, geom_tag: str, outcome: str, b_shots: int, t_end: float) -> None:
    oc_tag = {"win": "DUSURDU", "loss": "VURULDU", "trade": "TAKAS", "draw": "BERABERE"}[outcome]
    src_dir = record_dir / src_name
    dst_dir = record_dir / f"{opp_label}_{geom_tag}__{oc_tag}_{b_shots}f_{int(round(t_end))}s"
    if src_dir.exists():
        if dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)
        src_dir.rename(dst_dir)


def _init_worker() -> None:
    torch.set_num_threads(1)


def _run_eval_match(args):
    if len(args) == 10:
        model_path, opp_kind, opp_spec, opp_label, geom_spec, seed_r, record_dir_str, do_record, sensors, sensor_cfg = args
    else:
        model_path, opp_kind, opp_spec, opp_label, geom_spec, seed_r, record_dir_str, do_record = args
        sensors, sensor_cfg = False, None
    sc = build_scenario(geom_spec, sensors=sensors, sensor_config=sensor_cfg)
    ctrl_b = V5ModelController(
        "blue", model_path, deterministic=True, record_insights=do_record,
        collect_obs_stride=(12 if opp_kind == "cpp" else 0),
    )
    ctrl_r = (
        make_cpp_controller("red", preset=opp_spec, is_2d=True, seed=seed_r, jitter_pct=0.0)
        if opp_kind == "cpp"
        else V5ModelController("red", opp_spec, deterministic=True, record_insights=False)
    )
    tel = _MatchTelemetry(V5RewardConfig())

    def _exec(recorder):
        sess = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=recorder)
        sess.start()
        phi = picture_energy_potential(ctrl_b.picture, tel.cfg)
        step_counter = 0
        while not sess.is_over:
            sess.step()
            step_counter += 1
            tel.on_tick_events(sess.packets["blue"].get("events", ()))
            if step_counter % DECISION_TICKS == 0 or sess.is_over:
                phi, winchester = tel.on_decision(ctrl_b.picture, float(sess.time_s), sess.packets, phi, sess.is_over)
                if do_record:
                    ctrl_b.set_reward_insight(tel.last_step_parts, tel.total_reward)
                if winchester or sess.is_over:
                    if do_record and recorder is not None and ctrl_b.agent_pilot.insight is not None:
                        final_insight = dict(ctrl_b.agent_pilot.insight)
                        final_insight.update(ctrl_b._external_reward_cols or {})
                        ctrl_b.agent_pilot.insight = final_insight
                        final_dec = ctrl_b.agent_pilot.decide(ctrl_b.picture)
                        final_ann = {
                            **engagement_annotations(ctrl_b.picture, radar_range_nm=ctrl_b._radar_range_nm),
                            **ctrl_b._annotate(final_dec),
                        }
                        recorder.record_annotations("blue", final_ann)
                    if winchester:
                        break
        b_hp = float(sess.packets["blue"]["own"]["health"])
        r_hp = float(sess.packets["red"]["own"]["health"])
        b_shots = count_shots(sess.packets["blue"])
        r_shots = count_shots(sess.packets["red"])
        t_end = float(sess.time_s)
        sess.finish()
        return b_hp, r_hp, b_shots, r_shots, t_end

    rec_name = f"{Path(model_path).stem}_vs_{opp_label}_{geom_spec.tag}"
    if do_record and record_dir_str:
        rec_base = Path(record_dir_str)
        rec_base.mkdir(parents=True, exist_ok=True)
        if (rec_base / rec_name).exists():
            shutil.rmtree(rec_base / rec_name, ignore_errors=True)
        with Recorder(rec_base, scenario=sc, name=rec_name, protocol=PROTOCOL_VERSION) as rec:
            b_hp, r_hp, b_shots, r_shots, t_end = _exec(rec)
    else:
        b_hp, r_hp, b_shots, r_shots, t_end = _exec(None)

    outcome = classify_outcome(b_hp, r_hp)
    if do_record and record_dir_str:
        _rename_recording(Path(record_dir_str), rec_name, opp_label, geom_spec.tag, outcome, b_shots, t_end)

    tot_a = max(1, sum(ctrl_b.action_counter.values()))
    tot_t = max(1, sum(ctrl_b.throttle_counter.values()))

    shot_order_hits = [idx + 1 for idx, sl in enumerate(tel.b_launch_slots) if sl in tel.b_hit_slots]
    hit_count = len(tel.b_hit_slots)
    if outcome in ("win", "trade") and hit_count == 0 and b_shots > 0:
        hit_count = 1
        if not shot_order_hits:
            shot_order_hits = [min(len(tel.b_launch_slots) or 1, b_shots)]
    r_hits = tel.r_hits + (1 if (outcome in ("loss", "trade") and tel.r_hits == 0 and r_shots > 0) else 0)
    obs_samples = np.stack(ctrl_b.collected_obs, axis=0).astype(np.float32) if ctrl_b.collected_obs else None

    return {
        "battery": opp_kind,
        "opp": opp_label,
        "geom": geom_spec.tag,
        "outcome": outcome,
        "shots": b_shots,
        "red_shots": r_shots,
        "red_hits": r_hits,
        "pitbull_count": len(tel.b_pitbull_slots),
        "hit_count": hit_count,
        "inside_nez_count": tel.b_inside_nez,
        "dl_lost_count": len(tel.b_dl_lost_slots - tel.b_pitbull_slots),
        "first_shot_s": round(tel.b_launch_times[0], 1) if tel.b_launch_times else None,
        "launch_ratios": [round(x, 3) for x in tel.b_launch_ratios],
        "shot_order_hits": shot_order_hits,
        "mach_avg": round(sum(tel.mach_samples) / len(tel.mach_samples), 3) if tel.mach_samples else 0.0,
        "mach_min": round(min(tel.mach_samples), 3) if tel.mach_samples else 0.0,
        "low_energy_pct": round(100.0 * tel.low_energy_steps / max(1, len(tel.mach_samples)), 2),
        "time_s": t_end,
        "reward": tel.total_reward,
        "reward_parts": tel.reward_parts,
        "straight_pct": 100.0 * ctrl_b.action_counter[STRAIGHT_INDEX] / tot_a,
        "left_pct": 100.0 * sum(ctrl_b.action_counter[i] for i in range(0, STRAIGHT_INDEX)) / tot_a,
        "right_pct": 100.0 * sum(ctrl_b.action_counter[i] for i in range(STRAIGHT_INDEX + 1, ACTION_COUNT)) / tot_a,
        "maneuver_shares": {ACTION_NAMES[i]: 100.0 * ctrl_b.action_counter[i] / tot_a for i in range(ACTION_COUNT)},
        "throttle_shares": {THROTTLE_NAMES[i]: 100.0 * ctrl_b.throttle_counter[i] / tot_t for i in range(THROTTLE_COUNT)},
        "obs_samples": obs_samples,
    }


def _summarize_rows(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    wins = sum(r["outcome"] == "win" for r in rows)
    losses = sum(r["outcome"] == "loss" for r in rows)
    trades = sum(r["outcome"] == "trade" for r in rows)
    draws = sum(r["outcome"] == "draw" for r in rows)
    shots = sum(r["shots"] for r in rows)
    red_shots = sum(r.get("red_shots", 0) for r in rows)
    red_hits = sum(r.get("red_hits", 0) for r in rows)
    pitbulls = sum(r.get("pitbull_count", 0) for r in rows)
    hits = sum(r.get("hit_count", 0) for r in rows)
    inside_nez = sum(r.get("inside_nez_count", 0) for r in rows)
    dl_lost = sum(r.get("dl_lost_count", 0) for r in rows)

    all_lr = [x for r in rows for x in r.get("launch_ratios", ())]
    first_shots = [r["first_shot_s"] for r in rows if r.get("first_shot_s") is not None]
    shot_order = {}
    for k in (1, 2, 3, 4):
        fired_k = sum(1 for r in rows if r["shots"] >= k)
        hits_k = sum(1 for r in rows if k in r.get("shot_order_hits", ()))
        if fired_k > 0:
            shot_order[str(k)] = {"fired": fired_k, "hits": hits_k, "pk_pct": round(100.0 * hits_k / fired_k, 1)}

    rp_keys = sorted({k for r in rows for k in r.get("reward_parts", {}).keys()})
    reward_parts = {k: round(sum(r.get("reward_parts", {}).get(k, 0.0) for r in rows) / n, 4) for k in rp_keys}
    maneuver_shares = {
        name: round(sum(r.get("maneuver_shares", {}).get(name, 0.0) for r in rows) / n, 2)
        for name in ACTION_NAMES
    }
    throttle_shares = {
        name: round(sum(r.get("throttle_shares", {}).get(name, 0.0) for r in rows) / n, 2)
        for name in THROTTLE_NAMES
    }
    return {
        "n": len(rows),
        "wins": wins,
        "losses": losses,
        "trades": trades,
        "draws": draws,
        "win_pct": round(100.0 * wins / n, 1),
        "survive_pct": round(100.0 * (wins + draws) / n, 1),
        "loss_pct": round(100.0 * losses / n, 1),
        "trade_pct": round(100.0 * trades / n, 1),
        "draw_pct": round(100.0 * draws / n, 1),
        "shots_total": shots,
        "avg_shots": round(shots / n, 2),
        "missile_eff": round(wins / max(1, shots), 3),
        "hits_total": hits,
        "pk_pct": round(100.0 * hits / max(1, shots), 1) if shots > 0 else 0.0,
        "pitbull_pct": round(100.0 * pitbulls / max(1, shots), 1) if shots > 0 else 0.0,
        "inside_nez_pct": round(100.0 * inside_nez / max(1, shots), 1) if shots > 0 else 0.0,
        "dl_lost_pct": round(100.0 * dl_lost / max(1, shots), 1) if shots > 0 else 0.0,
        "mean_launch_ratio": round(sum(all_lr) / len(all_lr), 3) if all_lr else None,
        "mean_first_shot_s": round(sum(first_shots) / len(first_shots), 1) if first_shots else None,
        "red_shots_total": red_shots,
        "red_hits_total": red_hits,
        "red_missile_survival_pct": round(100.0 * max(0, red_shots - red_hits) / max(1, red_shots), 1) if red_shots > 0 else 100.0,
        "mach_avg": round(sum(r.get("mach_avg", 0.0) for r in rows) / n, 3),
        "mach_min": round(min((r.get("mach_min", 0.0) for r in rows), default=0.0), 3),
        "low_energy_pct": round(sum(r.get("low_energy_pct", 0.0) for r in rows) / n, 2),
        "shot_order": shot_order,
        "avg_time_s": round(sum(r["time_s"] for r in rows) / n, 1),
        "avg_reward": round(sum(r["reward"] for r in rows) / n, 3),
        "straight_pct": round(sum(r["straight_pct"] for r in rows) / n, 1),
        "left_pct": round(sum(r["left_pct"] for r in rows) / n, 1),
        "right_pct": round(sum(r["right_pct"] for r in rows) / n, 1),
        "reward_parts": reward_parts,
        "maneuver_shares": maneuver_shares,
        "throttle_shares": throttle_shares,
    }


def evaluate_model(
    model_path: str | Path,
    *,
    iosm_dir: str | Path | None = None,
    workers: int = 12,
    record_dir: str | Path | None = None,
    quiet: bool = False,
    config: AgentConfig | None = None,
) -> dict:
    model_path = str(Path(model_path).resolve())
    recurrent = is_recurrent_model(model_path)
    sensors = bool(config.ortam.gercekci_sensorler) if config is not None else recurrent
    sensor_cfg = (config.sensorler.to_sim_world_dict() if config is not None else SensorSettings().to_sim_world_dict()) if sensors else None
    geoms_10, geoms_5 = exam_geometries(sensors)

    rec_str = str(record_dir) if record_dir else ""
    tasks = []

    for preset in CPP_PRESETS:
        for gi, spec in enumerate(geoms_10):
            do_rec = bool(rec_str and gi in RECORD_GEOM_INDICES)
            tasks.append((model_path, "cpp", preset, preset, spec, 500 + gi, rec_str, do_rec, sensors, sensor_cfg))

    iosm_models = []
    if iosm_dir and Path(iosm_dir).is_dir():
        for preset in CPP_PRESETS:
            cand = Path(iosm_dir) / f"iosm_{preset}_ep10.zip"
            if cand.is_file():
                iosm_models.append((preset, str(cand.resolve())))
        for preset, mp in iosm_models:
            for gi, spec in enumerate(geoms_5):
                tasks.append((model_path, "iosm", mp, f"iosm_{preset}", spec, 900 + gi, rec_str, False, sensors, sensor_cfg))

    t0 = time.time()
    if not quiet:
        tag = "sensorlu" if sensors else "tam-bilgi"
        print(f"[Sinav/{tag}] {Path(model_path).name} | {len(tasks)} mac (60 C++ + {len(iosm_models)*5} IOSM-Orta)", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_run_eval_match, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if not quiet and (done % 15 == 0 or done == len(tasks)):
                print(f"  [{done:2d}/{len(tasks)}] tamamlandi ({time.time() - t0:.1f}s)", flush=True)

    def _pack(battery_key: str) -> dict:
        rows = [r for r in results if r["battery"] == battery_key]
        by_opp = defaultdict(list)
        for r in rows:
            by_opp[r["opp"]].append(r)
        return {
            "total": _summarize_rows(rows) if rows else None,
            "by_opp": {k: _summarize_rows(v) for k, v in sorted(by_opp.items())},
        }

    flights_sorted = sorted(
        (
            {
                "battery": r["battery"],
                "opp": r["opp"],
                "geom": r["geom"],
                "outcome": r["outcome"],
                "shots": r["shots"],
                "red_shots": r["red_shots"],
                "pitbull": r["pitbull_count"],
                "hits": r["hit_count"],
                "first_shot_s": r["first_shot_s"],
                "mach_avg": r["mach_avg"],
                "time_s": round(r["time_s"], 1),
                "reward": round(r["reward"], 3),
                "straight_pct": round(r["straight_pct"], 1),
            }
            for r in results
        ),
        key=lambda x: (x["battery"], x["opp"], x["geom"]),
    )

    obs_chunks = [r["obs_samples"] for r in results if r.get("obs_samples") is not None]
    on_policy_obs = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    xray = {} if recurrent else compute_model_xray(model_path, on_policy_obs=on_policy_obs, bc_model_path=DEFAULT_BC_MODEL)

    report = {
        "model": Path(model_path).name,
        "sensors": sensors,
        "elapsed_s": round(time.time() - t0, 1),
        "cpp_60": _pack("cpp"),
        "iosm_30": _pack("iosm"),
        "flights": flights_sorted,
        "xray": xray,
    }
    if not quiet:
        print(format_report(report))
    return report


def evaluate_mini(
    model_path: str | Path,
    *,
    workers: int = 12,
    bc_model_path: str | Path = DEFAULT_BC_MODEL,
    config: AgentConfig | None = None,
) -> dict:
    """50k mini-degerlendirme: 12 gercek C++ maci (6 pilot x 2 geometri) + (MLP'de rontgen)."""
    model_path = str(Path(model_path).resolve())
    recurrent = is_recurrent_model(model_path)
    sensors = bool(config.ortam.gercekci_sensorler) if config is not None else recurrent
    sensor_cfg = (config.sensorler.to_sim_world_dict() if config is not None else SensorSettings().to_sim_world_dict()) if sensors else None
    geoms_10, _ = exam_geometries(sensors)
    tasks = [
        (model_path, "cpp", preset, preset, geoms_10[gi], 500 + gi, "", False, sensors, sensor_cfg)
        for preset in CPP_PRESETS
        for gi in RECORD_GEOM_INDICES
    ]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), initializer=_init_worker) as pool:
        for fut in as_completed([pool.submit(_run_eval_match, t) for t in tasks]):
            results.append(fut.result())

    obs_chunks = [r["obs_samples"] for r in results if r.get("obs_samples") is not None]
    on_policy_obs = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    xray = {} if recurrent else compute_model_xray(model_path, on_policy_obs=on_policy_obs, bc_model_path=bc_model_path)
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "cpp_12": _summarize_rows(results),
        "xray": xray,
    }


def format_report(report: dict) -> str:
    lines = [f"\n=== V5 KARNE: {report['model']} ({report['elapsed_s']:.1f}s) ==="]
    for title, key in (("ANA SINAV — 6 GERCEK C++ (60 MAC)", "cpp_60"), ("ILERLEME NABZI — IOSM-ORTA (30 MAC)", "iosm_30")):
        sec = report.get(key)
        if not sec or not sec["total"]:
            continue
        lines.append(f"\n--- {title} ---")
        hdr = f"{'Rakip':<20} | {'Mac':>3} | {'Dus%':>5} | {'Olm%':>5} | {'Tak%':>5} | {'Ber%':>5} | {'Atis':>4} | {'Pk%':>5} | {'Pit%':>5} | {'Mach':>4} | {'Odul':>6} | {'Duz%':>5}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for opp, s in sec["by_opp"].items():
            lines.append(
                f"{opp:<20} | {s['n']:3d} | {s['win_pct']:5.1f} | {s['loss_pct']:5.1f} | {s['trade_pct']:5.1f} | "
                f"{s['draw_pct']:5.1f} | {s['avg_shots']:4.2f} | {s.get('pk_pct', 0):5.1f} | {s.get('pitbull_pct', 0):5.1f} | "
                f"{s.get('mach_avg', 0):4.2f} | {s['avg_reward']:+6.2f} | {s['straight_pct']:5.1f}"
            )
        t = sec["total"]
        lines.append("-" * len(hdr))
        lines.append(
            f"{'TOPLAM':<20} | {t['n']:3d} | {t['win_pct']:5.1f} | {t['loss_pct']:5.1f} | {t['trade_pct']:5.1f} | "
            f"{t['draw_pct']:5.1f} | {t['avg_shots']:4.2f} | {t.get('pk_pct', 0):5.1f} | {t.get('pitbull_pct', 0):5.1f} | "
            f"{t.get('mach_avg', 0):4.2f} | {t['avg_reward']:+6.2f} | {t['straight_pct']:5.1f}"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="60 C++ + 30 IOSM-Orta standart degerlendirme (v5 ve v6).")
    parser.add_argument("--config", type=Path, default=None, help="Opsiyonel yapilandirma YAML dosyasi.")
    parser.add_argument("--model", type=Path, required=True, help="Test edilecek SB3 PPO .zip modeli.")
    parser.add_argument("--iosm-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record", action="store_true", help="Her C++ rakibinden 2 geometriyi BVR-Viewer icin kaydet.")
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_agent_config(args.config) if args.config else None
    iosm_dir = args.iosm_dir or (cfg.iosm_klasoru if cfg else Path("ajanlar/ajan_v5/models/iosm"))
    stem = args.model.stem
    rec_group = "ajan_v6" if (cfg and cfg.ortam.gercekci_sensorler) or is_recurrent_model(args.model) else "ajan_v5"
    if args.record_dir is not None:
        rec_dir = args.record_dir
    elif args.record:
        if stem == "bc_init":
            rec_dir = Path(RECORDINGS_DIRECTORY) / rec_group / "01_bc_baslangic"
        elif stem.endswith("_final"):
            rec_dir = Path(RECORDINGS_DIRECTORY) / rec_group / args.model.parent.name / "final"
        else:
            rec_dir = Path(RECORDINGS_DIRECTORY) / rec_group / f"sinav_{stem}"
    else:
        rec_dir = None
    report = evaluate_model(args.model, iosm_dir=iosm_dir, workers=args.workers, record_dir=rec_dir, config=cfg)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        txt_out, json_out = args.out_dir / "karne.txt", args.out_dir / "karne.json"
    elif stem == "bc_init":
        txt_out, json_out = args.model.parent / "bc_baslangic_karne.txt", args.model.parent / "bc_baslangic_karne.json"
    elif stem == "ajan_v5_final":
        txt_out, json_out = args.model.parent / "final_karne.txt", args.model.parent / "final_karne.json"
    else:
        txt_out, json_out = args.model.with_suffix(".karne.txt"), args.model.with_suffix(".karne.json")

    txt_out.write_text(format_report(report), encoding="utf-8")
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Karne kaydedildi: {json_out}")
    if rec_dir:
        print(f"Insight'li BVR-Viewer kayitlari: {rec_dir}")


if __name__ == "__main__":
    main()
