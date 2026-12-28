"""6 pilot tipini bvr-sim uzerinde yaristirir, maclari BVR-Viewer icin kaydeder ve ozet rapor uretir.

Kullanim (workspace-sade klasorunden):
    .venv/Scripts/python.exe projects/otopilot_cpp_multi_pilot/python/run_tournament.py --altitude 6000 --matches-per-pair 1 --name turnuva_6km
"""
from __future__ import annotations

import argparse
import copy
import csv
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "packages" / "bvr-sim"))
sys.path.insert(0, str(ROOT / "python"))

from multi_pilot_controller import MultiPilotController, list_presets
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY, load_scenario
from simulator.session import PROTOCOL_VERSION, Session


def make_scenario(range_nm: float, blue_hdg_offset: float, red_hdg_offset: float, duration_s: float = 600.0, ammo: int = 4, altitude_m: float = 10000.0):
    sc = copy.deepcopy(load_scenario())
    sc["world"]["duration_s"] = duration_s
    sc["world"]["sleep_s"] = 0.0
    sc["agents"]["blue"]["ammo"] = {"aim120c5": ammo}
    sc["agents"]["red"]["ammo"] = {"aim120c5": ammo}
    sc["agents"]["blue"]["throttle"] = 0.45
    sc["agents"]["red"]["throttle"] = 0.45
    sc["agents"]["blue"]["spawn"].update(lat=59.0, long=18.0, alt=altitude_m, vel=300.0, heading=blue_hdg_offset % 360.0)
    sc["agents"]["red"]["spawn"].update(
        lat=59.0 + range_nm / 60.0,
        long=18.0,
        alt=altitude_m,
        vel=300.0,
        heading=(180.0 + red_hdg_offset) % 360.0,
    )
    return sc


def run_one_match(args):
    blue_preset, red_preset, match_idx, is_2d, jitter_pct, duration_s, altitude_m, record_dir_str, kills_only = args
    ranges = [45.0, 55.0, 65.0, 50.0]
    hdg_offsets = [(0.0, 0.0), (15.0, -10.0), (-15.0, 10.0), (20.0, 20.0)]
    r_nm = ranges[match_idx % len(ranges)]
    b_off, r_off = hdg_offsets[match_idx % len(hdg_offsets)]
    sc = make_scenario(r_nm, b_off, r_off, duration_s=duration_s, ammo=4, altitude_m=altitude_m)

    seed_b = 1000 + match_idx * 31 + abs(hash(blue_preset)) % 997
    seed_r = 2000 + match_idx * 37 + abs(hash(red_preset)) % 997
    ctrl_b = MultiPilotController("blue", preset=blue_preset, is_2d=is_2d, seed=seed_b, jitter_pct=jitter_pct)
    ctrl_r = MultiPilotController("red", preset=red_preset, is_2d=is_2d, seed=seed_r, jitter_pct=jitter_pct)

    max_thr = {"blue": 0.0, "red": 0.0}
    min_alt_m = {"blue": 1e9, "red": 1e9}
    max_alt_m = {"blue": 0.0, "red": 0.0}
    shots = {"blue": 0, "red": 0}
    rec_path = None

    match_name = f"{blue_preset}_vs_{red_preset}_m{match_idx}"

    def _run(recorder):
        session = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=recorder)
        session.start()
        while not session.is_over:
            session.step()
            if session.tick % 12 == 0:
                for aid in ("blue", "red"):
                    own = session.packets[aid]["own"]
                    kin = own["kinematics"]
                    cmd = own["applied_command"]
                    max_thr[aid] = max(max_thr[aid], float(cmd.get("throttle", 0.0)))
                    min_alt_m[aid] = min(min_alt_m[aid], float(kin["alt_m"]))
                    max_alt_m[aid] = max(max_alt_m[aid], float(kin["alt_m"]))
        for aid in ("blue", "red"):
            shots[aid] = sum(1 for w in session.packets[aid]["weapons"] if w["state"] != "ready")
        b_hp = float(session.packets["blue"]["own"]["health"])
        r_hp = float(session.packets["red"]["own"]["health"])
        t_end = session.time_s
        session.finish()
        return b_hp, r_hp, t_end

    if record_dir_str:
        rec_base = Path(record_dir_str)
        rec_base.mkdir(parents=True, exist_ok=True)
        with Recorder(rec_base, scenario=sc, name=match_name, protocol=PROTOCOL_VERSION) as recorder:
            rec_path = recorder.directory
            b_hp, r_hp, t_end = _run(recorder)
    else:
        b_hp, r_hp, t_end = _run(None)

    if b_hp > 0 and r_hp <= 0:
        outcome = "blue_win"
    elif r_hp > 0 and b_hp <= 0:
        outcome = "red_win"
    elif b_hp <= 0 and r_hp <= 0:
        outcome = "trade"
    else:
        outcome = "timeout"

    if kills_only and outcome == "timeout" and rec_path is not None and rec_path.exists():
        shutil.rmtree(rec_path, ignore_errors=True)
        rec_path = None

    return {
        "match_name": match_name,
        "blue": blue_preset,
        "red": red_preset,
        "range_nm": r_nm,
        "altitude_m": altitude_m,
        "outcome": outcome,
        "time_s": t_end,
        "shots": shots,
        "max_thr": max_thr,
        "min_alt_m": min_alt_m,
        "max_alt_m": max_alt_m,
        "recording": str(rec_path) if rec_path else "",
    }


def main():
    parser = argparse.ArgumentParser(description="6 pilotlu BVR round-robin turnuvasi (BVR-Viewer kayitli).")
    parser.add_argument("--matches-per-pair", type=int, default=1, help="Her sirali cift icin mac sayisi (1 -> 30 mac, 2 -> 60 mac).")
    parser.add_argument("--workers", type=int, default=6, help="Paralel isci sayisi.")
    parser.add_argument("--3d", dest="is_3d", action="store_true", help="3D zarf (AB + 6g + dalis); verilmezse 2D zarf.")
    parser.add_argument("--jitter", type=float, default=0.0, help="Esik jitter orani (0 = kapali, orn. 0.08).")
    parser.add_argument("--duration", type=float, default=600.0, help="Azami mac suresi, s.")
    parser.add_argument("--altitude", type=float, default=10000.0, help="Baslangic irtifasi, MSL metre (orn. 6000, 8000, 10000).")
    parser.add_argument("--name", default=None, help="Turnuva kayit klasoru adi (recordings/<name>); yoksa otomatik.")
    parser.add_argument("--no-record", action="store_true", help="BVR-Viewer ucus kayitlarini yazma (yalniz ozet rapor).")
    parser.add_argument("--record-kills-only", action="store_true", help="Yalniz dusurme/takas olan maclarin ucus kaydini sakla.")
    args = parser.parse_args()

    is_2d = not args.is_3d
    mode_tag = "2d" if is_2d else "3d"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tourney_name = args.name or f"turnuva_{mode_tag}_{int(args.altitude)}m_{stamp}"
    tourney_dir = Path(RECORDINGS_DIRECTORY) / tourney_name
    tourney_dir.mkdir(parents=True, exist_ok=True)
    record_dir_str = "" if args.no_record else str(tourney_dir)

    presets = list_presets()
    tasks = []
    for i, b in enumerate(presets):
        for j, r in enumerate(presets):
            if i == j:
                continue
            for m in range(args.matches_per_pair):
                tasks.append((b, r, m, is_2d, args.jitter, args.duration, args.altitude, record_dir_str, args.record_kills_only))

    t0 = time.time()
    print(f"Kayit klasoru: {tourney_dir}", flush=True)
    print(f"Turnuva basliyor: {len(presets)} pilot, {len(tasks)} mac ({mode_tag.upper()}, alt={args.altitude:.0f}m, jitter={args.jitter})", flush=True)

    stats = {p: defaultdict(float) for p in presets}
    pair_wins = defaultdict(lambda: [0, 0, 0, 0])  # b_win, r_win, trade, timeout
    all_results = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one_match, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            all_results.append(res)
            done += 1
            b, r, oc = res["blue"], res["red"], res["outcome"]
            idx = {"blue_win": 0, "red_win": 1, "trade": 2, "timeout": 3}[oc]
            pair_wins[(b, r)][idx] += 1

            for side, p, opp_win, self_win in (("blue", b, "red_win", "blue_win"), ("red", r, "blue_win", "red_win")):
                s = stats[p]
                s["games"] += 1
                if oc == self_win:
                    s["win"] += 1
                elif oc == opp_win:
                    s["loss"] += 1
                elif oc == "trade":
                    s["trade"] += 1
                else:
                    s["timeout"] += 1
                s["shots"] += res["shots"][side]
                s["time_s"] += res["time_s"]
                s["max_thr"] = max(s["max_thr"], res["max_thr"][side])
                s["min_alt_m"] = min(s["min_alt_m"] if s["min_alt_m"] > 0 else 1e9, res["min_alt_m"][side])
                s["max_alt_m"] = max(s["max_alt_m"], res["max_alt_m"][side])

            if done % 10 == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] tamamlandi ({time.time() - t0:.1f}s)", flush=True)

    lines = []
    lines.append(f"Turnuva: {tourney_name} | {mode_tag.upper()} | alt={args.altitude:.0f}m | jitter={args.jitter} | {len(tasks)} mac")
    lines.append("")
    lines.append("=== GENEL SIRALAMA ===")
    header = f"{'Pilot':<16} | {'Mac':>3} | {'Gal%':>5} | {'Mag%':>5} | {'Tak%':>5} | {'Ber%':>5} | {'Atis':>4} | {'Sure':>5} | {'MaxThr':>6} | {'Alt(m)':>11}"
    lines.append(header)
    lines.append("-" * len(header))
    ranked = sorted(presets, key=lambda p: (stats[p]["win"] - stats[p]["loss"]) / max(1, stats[p]["games"]), reverse=True)
    for p in ranked:
        s = stats[p]
        g = max(1, s["games"])
        lines.append(
            f"{p:<16} | {int(g):3d} | {100*s['win']/g:5.1f} | {100*s['loss']/g:5.1f} | "
            f"{100*s['trade']/g:5.1f} | {100*s['timeout']/g:5.1f} | {s['shots']/g:4.2f} | "
            f"{s['time_s']/g:5.0f} | {s['max_thr']:6.2f} | {s['min_alt_m']:5.0f}-{s['max_alt_m']:5.0f}"
        )

    lines.append("")
    lines.append("=== IKILI KARSILASMA (Satir = Mavi, Sutun = Kirmizi; format: W-L-T-D) ===")
    short = {p: p[:10] for p in presets}
    lines.append(f"{'':<16} " + " ".join(f"{short[r]:>11}" for r in presets))
    for b in presets:
        cells = []
        for r in presets:
            if b == r:
                cells.append(f"{'---':>11}")
            else:
                w, l, t, d = pair_wins[(b, r)]
                cells.append(f"{w}-{l}-{t}-{d}".rjust(11))
        lines.append(f"{b:<16} " + " ".join(cells))

    report_text = "\n".join(lines) + "\n"
    print("\n" + report_text)

    ozet_path = tourney_dir / "ozet.txt"
    ozet_path.write_text(report_text, encoding="utf-8")

    csv_path = tourney_dir / "sonuclar.csv"
    all_results.sort(key=lambda x: x["match_name"])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["match_name", "blue", "red", "altitude_m", "range_nm", "outcome", "time_s", "blue_shots", "red_shots", "blue_max_thr", "red_max_thr", "recording"])
        for res in all_results:
            writer.writerow([
                res["match_name"], res["blue"], res["red"], res["altitude_m"], res["range_nm"],
                res["outcome"], f"{res['time_s']:.1f}", res["shots"]["blue"], res["shots"]["red"],
                f"{res['max_thr']['blue']:.2f}", f"{res['max_thr']['red']:.2f}", res["recording"],
            ])

    print(f"Ozet rapor : {ozet_path}")
    print(f"CSV sonuc  : {csv_path}")


if __name__ == "__main__":
    main()
