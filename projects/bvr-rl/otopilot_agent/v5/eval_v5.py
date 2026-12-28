"""ajan_v5.0 Standart Degerlendirme Karnesi:
  - Ana Sinav    : 60 mac (6 gercek C++ pilotu x 10 sabit 10 km geometri, jitter=0)
  - Ilerleme     : 30 mac (6 IOSM-Orta BC rakibi x 5 sabit 10 km geometri, --iosm-dir verilirse)
  - Kayit        : --record ile her rakipten 1 mac insight.py aciklamali BVR-Viewer kaydi olarak recordings/ altina
  - Cikti        : karne.txt + karne.json

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\eval_v5.py `
      --model ajanlar\ajan_v5\models\bc_init.zip `
      --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12 --record
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[4]
MULTI_PILOT_PY = WORKSPACE / "projects" / "otopilot_cpp_multi_pilot" / "python"
if str(MULTI_PILOT_PY) not in sys.path:
    sys.path.insert(0, str(MULTI_PILOT_PY))

from multi_pilot_controller import MultiPilotController
from otopilot_agent.env.actions import ACTION_COUNT
from otopilot_agent.env.reward import V5RewardConfig, compute_step_reward, picture_energy_potential
from otopilot_agent.v5.model_controller import STRAIGHT_INDEX, V5ModelController
from otopilot_agent.v5.scenarios import CPP_PRESETS, DECISION_TICKS, EXAM_GEOMETRIES_5, EXAM_GEOMETRIES_10, build_scenario
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.session import PROTOCOL_VERSION, Session


def _run_eval_match(args):
    model_path, opp_kind, opp_spec, opp_label, geom_spec, seed_r, record_dir_str, do_record = args
    sc = build_scenario(geom_spec)
    ctrl_b = V5ModelController("blue", model_path, deterministic=True, record_insights=do_record)
    if opp_kind == "cpp":
        ctrl_r = MultiPilotController("red", preset=opp_spec, is_2d=True, seed=seed_r, jitter_pct=0.0)
    else:
        ctrl_r = V5ModelController("red", opp_spec, deterministic=True, record_insights=False)

    reward_cfg = V5RewardConfig()
    total_reward = 0.0

    def _exec(recorder):
        nonlocal total_reward
        sess = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=recorder)
        sess.start()
        phi = picture_energy_potential(ctrl_b.picture, reward_cfg)
        step_counter = 0
        while not sess.is_over:
            sess.step()
            step_counter += 1
            if step_counter % DECISION_TICKS == 0 or sess.is_over:
                b_hp = float(sess.packets["blue"]["own"]["health"])
                r_hp = float(sess.packets["red"]["own"]["health"])
                parts, phi = compute_step_reward(
                    phi_before=phi,
                    picture_after=ctrl_b.picture,
                    is_agent_down=(b_hp <= 0.0),
                    is_enemy_down=(r_hp <= 0.0),
                    is_episode_over=sess.is_over,
                    cfg=reward_cfg,
                )
                total_reward += sum(parts.values())
        b_hp = float(sess.packets["blue"]["own"]["health"])
        r_hp = float(sess.packets["red"]["own"]["health"])
        b_shots = sum(1 for w in sess.packets["blue"]["weapons"] if w["state"] != "ready")
        t_end = float(sess.time_s)
        sess.finish()
        return b_hp, r_hp, b_shots, t_end

    if do_record and record_dir_str:
        rec_base = Path(record_dir_str)
        rec_base.mkdir(parents=True, exist_ok=True)
        rec_name = f"{Path(model_path).stem}_vs_{opp_label}_{geom_spec.tag}"
        with Recorder(rec_base, scenario=sc, name=rec_name, protocol=PROTOCOL_VERSION) as rec:
            b_hp, r_hp, b_shots, t_end = _exec(rec)
    else:
        b_hp, r_hp, b_shots, t_end = _exec(None)

    outcome = "win" if (b_hp > 0 and r_hp <= 0) else ("trade" if (b_hp <= 0 and r_hp <= 0) else ("loss" if b_hp <= 0 else "draw"))
    tot_a = max(1, sum(ctrl_b.action_counter.values()))
    return {
        "battery": opp_kind,
        "opp": opp_label,
        "geom": geom_spec.tag,
        "outcome": outcome,
        "shots": b_shots,
        "time_s": t_end,
        "reward": total_reward,
        "straight_pct": 100.0 * ctrl_b.action_counter[STRAIGHT_INDEX] / tot_a,
        "left_pct": 100.0 * sum(ctrl_b.action_counter[i] for i in range(0, STRAIGHT_INDEX)) / tot_a,
        "right_pct": 100.0 * sum(ctrl_b.action_counter[i] for i in range(STRAIGHT_INDEX + 1, ACTION_COUNT)) / tot_a,
    }


def _summarize_rows(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    wins = sum(r["outcome"] == "win" for r in rows)
    losses = sum(r["outcome"] == "loss" for r in rows)
    trades = sum(r["outcome"] == "trade" for r in rows)
    draws = sum(r["outcome"] == "draw" for r in rows)
    shots = sum(r["shots"] for r in rows)
    return {
        "n": len(rows),
        "win_pct": round(100.0 * wins / n, 1),
        "survive_pct": round(100.0 * (wins + draws) / n, 1),
        "loss_pct": round(100.0 * losses / n, 1),
        "trade_pct": round(100.0 * trades / n, 1),
        "draw_pct": round(100.0 * draws / n, 1),
        "avg_shots": round(shots / n, 2),
        "missile_eff": round(wins / max(1, shots), 3),
        "avg_time_s": round(sum(r["time_s"] for r in rows) / n, 1),
        "avg_reward": round(sum(r["reward"] for r in rows) / n, 3),
        "straight_pct": round(sum(r["straight_pct"] for r in rows) / n, 1),
        "left_pct": round(sum(r["left_pct"] for r in rows) / n, 1),
        "right_pct": round(sum(r["right_pct"] for r in rows) / n, 1),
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
            tasks.append((model_path, "cpp", preset, preset, spec, 500 + gi, rec_str, bool(rec_str and gi == 0)))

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

    report = {
        "model": Path(model_path).name,
        "elapsed_s": round(time.time() - t0, 1),
        "cpp_60": _pack("cpp"),
        "iosm_30": _pack("iosm"),
    }

    if not quiet:
        print(format_report(report))
    return report


def format_report(report: dict) -> str:
    lines = [f"\n=== V5 KARNE: {report['model']} ({report['elapsed_s']:.1f}s) ==="]
    for title, key in (("ANA SINAV — 6 GERCEK C++ (60 MAC)", "cpp_60"), ("ILERLEME NABZI — IOSM-ORTA (30 MAC)", "iosm_30")):
        sec = report.get(key)
        if not sec or not sec["total"]:
            continue
        lines.append(f"\n--- {title} ---")
        hdr = f"{'Rakip':<20} | {'Mac':>3} | {'Dus%':>5} | {'Olm%':>5} | {'Tak%':>5} | {'Ber%':>5} | {'Atis':>4} | {'Odul':>6} | {'Duz%':>5} | {'Sol/Sag%':>9}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for opp, s in sec["by_opp"].items():
            lines.append(
                f"{opp:<20} | {s['n']:3d} | {s['win_pct']:5.1f} | {s['loss_pct']:5.1f} | {s['trade_pct']:5.1f} | "
                f"{s['draw_pct']:5.1f} | {s['avg_shots']:4.2f} | {s['avg_reward']:+6.2f} | {s['straight_pct']:5.1f} | {s['left_pct']:4.1f}/{s['right_pct']:4.1f}"
            )
        t = sec["total"]
        lines.append("-" * len(hdr))
        lines.append(
            f"{'TOPLAM':<20} | {t['n']:3d} | {t['win_pct']:5.1f} | {t['loss_pct']:5.1f} | {t['trade_pct']:5.1f} | "
            f"{t['draw_pct']:5.1f} | {t['avg_shots']:4.2f} | {t['avg_reward']:+6.2f} | {t['straight_pct']:5.1f} | {t['left_pct']:4.1f}/{t['right_pct']:4.1f}"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="ajan_v5.0 60 C++ + 30 IOSM-Orta standart degerlendirme.")
    parser.add_argument("--model", type=Path, required=True, help="Test edilecek SB3 PPO .zip modeli.")
    parser.add_argument("--iosm-dir", type=Path, default=Path("ajanlar/ajan_v5/models/iosm"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record", action="store_true", help="Her C++ rakibinden 1 maci insight'li olarak recordings/ altina kaydet.")
    parser.add_argument("--out-dir", type=Path, default=None, help="karne.txt ve karne.json kayit klasoru.")
    args = parser.parse_args()

    rec_dir = (Path(RECORDINGS_DIRECTORY) / f"sinav_{args.model.stem}") if args.record else None
    report = evaluate_model(args.model, iosm_dir=args.iosm_dir, workers=args.workers, record_dir=rec_dir)

    out_dir = args.out_dir or (args.model.parent / f"karne_{args.model.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "karne.txt").write_text(format_report(report), encoding="utf-8")
    (out_dir / "karne.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Karne kaydedildi: {out_dir}")
    if rec_dir:
        print(f"Insight'li BVR-Viewer kayitlari: {rec_dir}")


if __name__ == "__main__":
    main()
