r"""ajan_v5 Standart Degerlendirme Karnesi:
  - Ana Sinav    : 60 mac (6 gercek C++ pilotu x 10 sabit 10 km geometri, jitter=0)
  - Ilerleme     : 30 mac (6 IOSM-Orta BC rakibi x 5 sabit 10 km geometri, --iosm-dir verilirse)
  - Kayit        : --record ile her C++ rakibinden 2 geometri (30nm_headon + 50nm_cross_r)
                   insight.py aciklamali BVR-Viewer kaydi olarak recordings/ajan_v5/ altina
  - Cikti        : karne.txt + karne.json (odul kalemleri, manevra/itki paylari, fuze/Mach telemetrisi, tekil ucuslar)

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\eval_v5.py `
      --model ajanlar\ajan_v5\models\bc_init.zip `
      --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12 --record
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[4]
MULTI_PILOT_PY = WORKSPACE / "projects" / "otopilot_cpp_multi_pilot" / "python"
if str(MULTI_PILOT_PY) not in sys.path:
    sys.path.insert(0, str(MULTI_PILOT_PY))

from bvr_pilots import engagement
from multi_pilot_controller import MultiPilotController
from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NAMES, THROTTLE_COUNT, THROTTLE_NAMES
from otopilot_agent.env.reward import REWARD_PARTS, V5RewardConfig, compute_step_reward, picture_energy_potential
from otopilot_agent.v5.model_controller import STRAIGHT_INDEX, V5ModelController
from otopilot_agent.v5.scenarios import (
    CPP_PRESETS,
    DECISION_TICKS,
    EXAM_GEOMETRIES_5,
    EXAM_GEOMETRIES_10,
    build_scenario,
    is_both_winchester,
)
from otopilot_agent.v5.xray_v5 import DEFAULT_BC_MODEL, compute_model_xray
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.session import PROTOCOL_VERSION, Session

# Kayit alinacak temsili geometriler: 0=50nm_headon (kafa-kafaya), 7=75nm_cross_r (uzun mesafe sag capraz)
RECORD_GEOM_INDICES = (0, 7)


def _run_eval_match(args):
    model_path, opp_kind, opp_spec, opp_label, geom_spec, seed_r, record_dir_str, do_record = args
    sc = build_scenario(geom_spec)
    # On-policy rontgen icin C++ maclarinda her 12 kararda bir (~15-20 an/mac) gozlem ornekle
    ctrl_b = V5ModelController(
        "blue", model_path, deterministic=True, record_insights=do_record,
        collect_obs_stride=(12 if opp_kind == "cpp" else 0),
    )
    if opp_kind == "cpp":
        ctrl_r = MultiPilotController("red", preset=opp_spec, is_2d=True, seed=seed_r, jitter_pct=0.0)
    else:
        ctrl_r = V5ModelController("red", opp_spec, deterministic=True, record_insights=False)

    reward_cfg = V5RewardConfig()
    total_reward = 0.0
    ep_reward_parts = {k: 0.0 for k in REWARD_PARTS}

    # Fuze & enerji telemetrisi
    b_launch_slots: list[int] = []
    b_launch_times: list[float] = []
    b_launch_ratios: list[float] = []
    b_inside_nez = 0
    b_pitbull_slots: set[int] = set()
    b_hit_slots: set[int] = set()
    b_dl_lost_slots: set[int] = set()
    seen_b_slots: set[int] = set()
    r_hits = 0
    mach_samples: list[float] = []
    low_energy_steps = 0

    def _exec(recorder):
        nonlocal total_reward, b_inside_nez, r_hits, low_energy_steps
        sess = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=recorder)
        sess.start()
        phi = picture_energy_potential(ctrl_b.picture, reward_cfg)
        step_counter = 0
        prev_pitbull_count = 0
        while not sess.is_over:
            sess.step()
            step_counter += 1

            # Olay takibi (her tick)
            for ev in sess.packets["blue"].get("events", ()):
                et = ev.get("type", "")
                ag = ev.get("agent", "")
                slot = ev.get("slot")
                if et == "missile_pitbull" and ag == "blue" and slot is not None:
                    b_pitbull_slots.add(int(slot))
                elif et == "missile_hit":
                    if ag == "blue" and slot is not None:
                        b_hit_slots.add(int(slot))
                    elif ag == "red":
                        r_hits += 1

            if step_counter % DECISION_TICKS == 0 or sess.is_over:
                pic = ctrl_b.picture
                if pic is not None and pic.own is not None:
                    mach = float(pic.own.mach)
                    mach_samples.append(mach)
                    if mach < reward_cfg.low_mach_threshold:
                        low_energy_steps += 1
                    for m in pic.own_missiles:
                        if m.state in ("in_flight", "ended") and m.slot not in seen_b_slots:
                            seen_b_slots.add(m.slot)
                            b_launch_slots.append(m.slot)
                            b_launch_times.append(float(sess.time_s))
                            if pic.enemy is not None:
                                rmax = max(engagement.wez_max_nm(pic.own, pic.enemy), 1e-3)
                                nez = max(engagement.nez_nm(pic.enemy, pic.own), 1e-3)
                                b_launch_ratios.append(float(pic.range_3d_nm) / rmax)
                                if float(pic.range_3d_nm) <= nez:
                                    b_inside_nez += 1
                        if m.state == "in_flight":
                            if m.is_pitbull:
                                b_pitbull_slots.add(m.slot)
                            elif m.guidance_mode == "inertial" and m.slot not in b_pitbull_slots:
                                b_dl_lost_slots.add(m.slot)

                b_hp = float(sess.packets["blue"]["own"]["health"])
                r_hp = float(sess.packets["red"]["own"]["health"])
                winchester = is_both_winchester(sess.packets)
                ep_done = sess.is_over or winchester
                new_pit = len(b_pitbull_slots) - prev_pitbull_count
                prev_pitbull_count = len(b_pitbull_slots)
                parts, phi = compute_step_reward(
                    phi_before=phi,
                    picture_after=pic,
                    is_agent_down=(b_hp <= 0.0),
                    is_enemy_down=(r_hp <= 0.0),
                    is_episode_over=ep_done,
                    new_pitbull_count=new_pit,
                    cfg=reward_cfg,
                )
                for k, v in parts.items():
                    ep_reward_parts[k] = ep_reward_parts.get(k, 0.0) + float(v)
                total_reward += sum(parts.values())
                if winchester:
                    break

        b_hp = float(sess.packets["blue"]["own"]["health"])
        r_hp = float(sess.packets["red"]["own"]["health"])
        b_shots = sum(1 for w in sess.packets["blue"]["weapons"] if w["state"] != "ready")
        r_shots = sum(1 for w in sess.packets["red"]["weapons"] if w["state"] != "ready")
        t_end = float(sess.time_s)
        sess.finish()
        return b_hp, r_hp, b_shots, r_shots, t_end

    if do_record and record_dir_str:
        rec_base = Path(record_dir_str)
        rec_base.mkdir(parents=True, exist_ok=True)
        rec_name = f"{Path(model_path).stem}_vs_{opp_label}_{geom_spec.tag}"
        if (rec_base / rec_name).exists():
            shutil.rmtree(rec_base / rec_name, ignore_errors=True)
        with Recorder(rec_base, scenario=sc, name=rec_name, protocol=PROTOCOL_VERSION) as rec:
            b_hp, r_hp, b_shots, r_shots, t_end = _exec(rec)
    else:
        b_hp, r_hp, b_shots, r_shots, t_end = _exec(None)

    outcome = "win" if (b_hp > 0 and r_hp <= 0) else ("trade" if (b_hp <= 0 and r_hp <= 0) else ("loss" if b_hp <= 0 else "draw"))
    if do_record and record_dir_str:
        oc_tag = {"win": "DUSURDU", "loss": "VURULDU", "trade": "TAKAS", "draw": "BERABERE"}[outcome]
        src_dir = Path(record_dir_str) / rec_name
        nice_name = f"{opp_label}_{geom_spec.tag}__{oc_tag}_{b_shots}f_{int(round(t_end))}s"
        dst_dir = Path(record_dir_str) / nice_name
        if src_dir.exists():
            if dst_dir.exists():
                shutil.rmtree(dst_dir, ignore_errors=True)
            src_dir.rename(dst_dir)
    tot_a = max(1, sum(ctrl_b.action_counter.values()))
    tot_t = max(1, sum(ctrl_b.throttle_counter.values()))

    # Atis sirasina gore isabet (1., 2., 3., 4. fuze)
    shot_order_hits = [idx + 1 for idx, sl in enumerate(b_launch_slots) if sl in b_hit_slots]
    hit_count = len(b_hit_slots)
    if outcome in ("win", "trade") and hit_count == 0 and b_shots > 0:
        hit_count = 1
        if not shot_order_hits:
            shot_order_hits = [min(len(b_launch_slots) or 1, b_shots)]
    if outcome in ("loss", "trade") and r_hits == 0 and r_shots > 0:
        r_hits = 1

    obs_samples = np.stack(ctrl_b.collected_obs, axis=0).astype(np.float32) if ctrl_b.collected_obs else None

    return {
        "battery": opp_kind,
        "opp": opp_label,
        "geom": geom_spec.tag,
        "outcome": outcome,
        "shots": b_shots,
        "red_shots": r_shots,
        "red_hits": r_hits,
        "pitbull_count": len(b_pitbull_slots),
        "hit_count": hit_count,
        "inside_nez_count": b_inside_nez,
        "dl_lost_count": len(b_dl_lost_slots - b_pitbull_slots),
        "first_shot_s": round(b_launch_times[0], 1) if b_launch_times else None,
        "launch_ratios": [round(x, 3) for x in b_launch_ratios],
        "shot_order_hits": shot_order_hits,
        "mach_avg": round(sum(mach_samples) / len(mach_samples), 3) if mach_samples else 0.0,
        "mach_min": round(min(mach_samples), 3) if mach_samples else 0.0,
        "low_energy_pct": round(100.0 * low_energy_steps / max(1, len(mach_samples)), 2),
        "time_s": t_end,
        "reward": total_reward,
        "reward_parts": ep_reward_parts,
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
) -> dict:
    model_path = str(Path(model_path).resolve())
    rec_str = str(record_dir) if record_dir else ""
    tasks = []

    # 1. 60 maclik Ana C++ Sinavi
    for preset in CPP_PRESETS:
        for gi, spec in enumerate(EXAM_GEOMETRIES_10):
            do_rec = bool(rec_str and gi in RECORD_GEOM_INDICES)
            tasks.append((model_path, "cpp", preset, preset, spec, 500 + gi, rec_str, do_rec))

    # 2. 30 maclik IOSM-Orta Sinavi (varsa *_ep10.zip)
    iosm_models = []
    if iosm_dir and Path(iosm_dir).is_dir():
        for preset in CPP_PRESETS:
            cand = Path(iosm_dir) / f"iosm_{preset}_ep10.zip"
            if cand.is_file():
                iosm_models.append((preset, str(cand.resolve())))
        for preset, mp in iosm_models:
            for gi, spec in enumerate(EXAM_GEOMETRIES_5):
                tasks.append((model_path, "iosm", mp, f"iosm_{preset}", spec, 900 + gi, rec_str, False))

    t0 = time.time()
    if not quiet:
        print(f"[Sinav] {Path(model_path).name} | {len(tasks)} mac (60 C++ + {len(iosm_models)*5} IOSM-Orta)", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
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

    # On-policy rontgen (C++ ucuslarindan toplanan gercek gozlemlerle)
    obs_chunks = [r["obs_samples"] for r in results if r.get("obs_samples") is not None]
    on_policy_obs = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    xray = compute_model_xray(model_path, on_policy_obs=on_policy_obs, bc_model_path=DEFAULT_BC_MODEL)

    report = {
        "model": Path(model_path).name,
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
) -> dict:
    """50k mini-degerlendirme: 12 gercek C++ maci (6 pilot x 2 geometri) + on-policy ag rontgeni (~25-30 sn)."""
    model_path = str(Path(model_path).resolve())
    tasks = []
    for preset in CPP_PRESETS:
        for gi in RECORD_GEOM_INDICES:
            tasks.append((model_path, "cpp", preset, preset, EXAM_GEOMETRIES_10[gi], 500 + gi, "", False))

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futs = [pool.submit(_run_eval_match, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())

    obs_chunks = [r["obs_samples"] for r in results if r.get("obs_samples") is not None]
    on_policy_obs = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    xray = compute_model_xray(model_path, on_policy_obs=on_policy_obs, bc_model_path=bc_model_path)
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
    parser = argparse.ArgumentParser(description="ajan_v5 60 C++ + 30 IOSM-Orta standart degerlendirme.")
    parser.add_argument("--model", type=Path, required=True, help="Test edilecek SB3 PPO .zip modeli.")
    parser.add_argument("--iosm-dir", type=Path, default=Path("ajanlar/ajan_v5/models/iosm"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record", action="store_true", help="Her C++ rakibinden 2 geometriyi insight'li olarak recordings/ajan_v5/ altina kaydet.")
    parser.add_argument("--record-dir", type=Path, default=None, help="Ozel BVR-Viewer kayit klasoru (verilmezse recordings/ajan_v5/<etiket>).")
    parser.add_argument("--out-dir", type=Path, default=None, help="karne.txt ve karne.json kayit klasoru.")
    args = parser.parse_args()

    stem = args.model.stem
    if args.record_dir is not None:
        rec_dir = args.record_dir
    elif args.record:
        if stem == "bc_init":
            rec_dir = Path(RECORDINGS_DIRECTORY) / "ajan_v5" / "01_bc_baslangic"
        elif stem == "ajan_v5_final":
            rec_dir = Path(RECORDINGS_DIRECTORY) / "ajan_v5" / args.model.parent.name / "final"
        else:
            rec_dir = Path(RECORDINGS_DIRECTORY) / "ajan_v5" / f"sinav_{stem}"
    else:
        rec_dir = None
    report = evaluate_model(args.model, iosm_dir=args.iosm_dir, workers=args.workers, record_dir=rec_dir)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "karne.txt").write_text(format_report(report), encoding="utf-8")
        (args.out_dir / "karne.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Karne kaydedildi: {args.out_dir}")
    elif stem == "bc_init":
        (args.model.parent / "bc_baslangic_karne.txt").write_text(format_report(report), encoding="utf-8")
        (args.model.parent / "bc_baslangic_karne.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Karne kaydedildi: {args.model.parent / 'bc_baslangic_karne.json'}")
    elif stem == "ajan_v5_final":
        (args.model.parent / "final_karne.txt").write_text(format_report(report), encoding="utf-8")
        (args.model.parent / "final_karne.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Karne kaydedildi: {args.model.parent / 'final_karne.json'}")
    else:
        (args.model.with_suffix(".karne.txt")).write_text(format_report(report), encoding="utf-8")
        (args.model.with_suffix(".karne.json")).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Karne kaydedildi: {args.model.with_suffix('.karne.json')}")
    if rec_dir:
        print(f"Insight'li BVR-Viewer kayitlari: {rec_dir}")


if __name__ == "__main__":
    main()
