r"""v6.1 Ön-Doğrulama (Yanlışlama) Turnuvası:
  5 Sensör-Yerel Parametrik Pilot (5x5 x N tohum) + spam_38nm_skate probu.
  RL eğitimine 3-4 saat harcamadan önce < 2 dakikada 3 matematiksel geçiş kapısını ölçer:
    Kapı 1 (Öldürücülük)      : 5x5 matriste Beraberlik <= %35, Temiz Düşürme (W+L) >= %40, Takas <= %20
    Kapı 2 (Anti-Spam)        : spam_38nm_skate probunun 5 arketipe karşı temiz Win <= %5
    Kapı 3 (Skate Kırılabilir): sn_skate_disciplined'a karşı en az 1 arketip temiz Win >= %35

Kullanım (workspace-sade klasöründen):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\sensor_tournament.py --arena-nm 65 --seeds 8 --workers 12
"""
from __future__ import annotations

import argparse
import math
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from bvr_pilots import geometry
from otopilot_agent.env.config import SensorSettings
from otopilot_agent.env.scenarios import (
    ALTITUDE_2D_M,
    AMMO_COUNT,
    build_scenario,
    classify_outcome,
    count_shots,
    is_both_winchester,
    sample_train_geometry,
)
from otopilot_agent.pilots.sensor_tactical import (
    TRAIN_SENSOR_PILOT_NAMES,
    arena_geometry_nm,
    make_sensor_pilot_controller,
)
from simulator.session import Session

OOB_GRACE_S = 10.0


def _dist_to_center_nm(pkt: dict, c_lat: float, c_lon: float) -> float:
    k = pkt["own"]["kinematics"]
    d_nm, _, _, _ = arena_geometry_nm(float(k["lat_deg"]), float(k["lon_deg"]), float(k["yaw_deg"]), c_lat, c_lon, 100.0)
    return d_nm


def _run_one_match(args):
    blue_name, red_name, seed_idx, arena_nm, duration_s, jitter_pct, range_lo, range_hi = args
    rng = random.Random(10000 + seed_idx * 97 + hash((blue_name, red_name)) % 997)
    spec = sample_train_geometry(rng, range_nm=(range_lo, range_hi))
    sensor_cfg = SensorSettings().to_sim_world_dict()
    sc = build_scenario(
        spec,
        duration_s=duration_s,
        ammo=AMMO_COUNT,
        sensors=True,
        sensor_config=sensor_cfg,
        altitude_m=ALTITUDE_2D_M,
    )
    # Saha merkezi iki uçağın tam ortası
    c_lat = 59.0 + 0.5 * (spec.range_nm / 60.0)
    c_lon = 18.0

    ctrl_b = make_sensor_pilot_controller(
        "blue", blue_name, seed=seed_idx * 17 + 1, jitter_pct=jitter_pct,
        arena_center_lat=c_lat, arena_center_lon=c_lon, arena_radius_nm=arena_nm,
    )
    ctrl_r = make_sensor_pilot_controller(
        "red", red_name, seed=seed_idx * 31 + 7, jitter_pct=jitter_pct,
        arena_center_lat=c_lat, arena_center_lon=c_lon, arena_radius_nm=arena_nm,
    )

    session = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=None)
    session.start()

    min_range_nm = spec.range_nm
    blue_oob_s = 0.0
    red_oob_s = 0.0
    dt_tick = 1.0 / 12.0
    oob_outcome = None

    while not session.is_over:
        session.step()
        kb = session.packets["blue"]["own"]["kinematics"]
        kr = session.packets["red"]["own"]["kinematics"]
        mean_lat = math.radians(0.5 * (kb["lat_deg"] + kr["lat_deg"]))
        dn = math.radians(kr["lat_deg"] - kb["lat_deg"]) * geometry.EARTH_RADIUS_NM
        de = math.radians(kr["lon_deg"] - kb["lon_deg"]) * geometry.EARTH_RADIUS_NM * math.cos(mean_lat)
        rng_now = math.hypot(dn, de)
        if rng_now < min_range_nm:
            min_range_nm = rng_now

        if arena_nm > 0.0:
            db = _dist_to_center_nm(session.packets["blue"], c_lat, c_lon)
            dr = _dist_to_center_nm(session.packets["red"], c_lat, c_lon)
            blue_oob_s = (blue_oob_s + dt_tick) if db > arena_nm else 0.0
            red_oob_s = (red_oob_s + dt_tick) if dr > arena_nm else 0.0
            if blue_oob_s >= OOB_GRACE_S and red_oob_s >= OOB_GRACE_S:
                oob_outcome = "trade_oob"
                break
            if blue_oob_s >= OOB_GRACE_S:
                oob_outcome = "blue_oob"
                break
            if red_oob_s >= OOB_GRACE_S:
                oob_outcome = "red_oob"
                break

        if is_both_winchester(session.packets):
            break

    b_hp = float(session.packets["blue"]["own"]["health"])
    r_hp = float(session.packets["red"]["own"]["health"])
    b_shots = count_shots(session.packets["blue"])
    r_shots = count_shots(session.packets["red"])
    t_end = float(session.time_s)
    session.finish()

    if oob_outcome == "blue_oob":
        outcome = "loss"
    elif oob_outcome == "red_oob":
        outcome = "win"
    elif oob_outcome == "trade_oob":
        outcome = "trade"
    else:
        outcome = classify_outcome(b_hp, r_hp)

    return {
        "blue": blue_name,
        "red": red_name,
        "outcome": outcome,
        "oob": oob_outcome,
        "b_shots": b_shots,
        "r_shots": r_shots,
        "b_shot_ranges": list(ctrl_b.shot_ranges_nm),
        "r_shot_ranges": list(ctrl_r.shot_ranges_nm),
        "min_range_nm": min_range_nm,
        "time_s": t_end,
    }


def run_tournament(arena_nm: float, duration_s: float, seeds: int, jitter_pct: float, workers: int, range_lo: float, range_hi: float):
    names = list(TRAIN_SENSOR_PILOT_NAMES)
    tasks = []
    # 5x5 matris
    for b in names:
        for r in names:
            for s in range(seeds):
                tasks.append((b, r, s, arena_nm, duration_s, jitter_pct, range_lo, range_hi))
    # Spam probu vs 5 arketip
    for r in names:
        for s in range(seeds):
            tasks.append(("spam_38nm_skate", r, s, arena_nm, duration_s, jitter_pct, range_lo, range_hi))

    t0 = time.time()
    print(
        f"[Yanlisama Turnuvasi] R_arena={arena_nm:.0f} NM | T_max={duration_s:.0f} s | "
        f"jitter=±{100*jitter_pct:.0f}% | {len(tasks)} mac ({workers} isci)...",
        flush=True,
    )

    matrix_rows = []
    spam_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one_match, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res["blue"] == "spam_38nm_skate":
                spam_rows.append(res)
            else:
                matrix_rows.append(res)
            if done % max(1, len(tasks) // 5) == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] tamamlandi ({time.time() - t0:.1f}s)", flush=True)

    # Özet istatistikler (5x5 matris)
    n_mat = len(matrix_rows)
    n_win = sum(r["outcome"] == "win" for r in matrix_rows)
    n_loss = sum(r["outcome"] == "loss" for r in matrix_rows)
    n_trade = sum(r["outcome"] == "trade" for r in matrix_rows)
    n_draw = sum(r["outcome"] == "draw" for r in matrix_rows)
    n_oob = sum(r["oob"] is not None for r in matrix_rows)
    clean_kill_pct = 100.0 * (n_win + n_loss) / max(1, n_mat)
    trade_pct = 100.0 * n_trade / max(1, n_mat)
    draw_pct = 100.0 * n_draw / max(1, n_mat)
    oob_pct = 100.0 * n_oob / max(1, n_mat)
    avg_min_r = sum(r["min_range_nm"] for r in matrix_rows) / max(1, n_mat)
    avg_t = sum(r["time_s"] for r in matrix_rows) / max(1, n_mat)
    all_shot_rng = [x for r in matrix_rows for x in r["b_shot_ranges"]]
    avg_shot_nm = sum(all_shot_rng) / max(1, len(all_shot_rng))
    under22_pct = 100.0 * sum(x <= 22.0 for x in all_shot_rng) / max(1, len(all_shot_rng))

    print(f"\n=== 5x5 SENSOR-YEREL MATRIS ({n_mat} mac, R_arena={arena_nm:.0f} NM, T={duration_s:.0f} s) ===")
    print(
        f"  Temiz Dusurme (W+L): {clean_kill_pct:5.1f}%  |  Takas: {trade_pct:5.1f}%  |  Berabere: {draw_pct:5.1f}%  |  "
        f"Saha Disi (OOB): {oob_pct:4.1f}%"
    )
    print(
        f"  Ort. Min Mesafe: {avg_min_r:4.1f} NM  |  Ort. Atis Menzili: {avg_shot_nm:4.1f} NM (<22 NM: {under22_pct:4.1f}%)  |  "
        f"Ort. Sure: {avg_t:5.1f} s"
    )

    # Pilot bazında tablo (Mavi olarak)
    print(f"\n{'Pilot (Mavi)':<24} | {'Win%':>5} | {'Los%':>5} | {'Trd%':>5} | {'Drw%':>5} | {'Atis':>4} | {'AtNM':>5} | {'MinR':>5} | {'OOB':>3}")
    print("-" * 86)
    by_blue = defaultdict(list)
    for r in matrix_rows:
        by_blue[r["blue"]].append(r)
    for name in names:
        rows = by_blue[name]
        m = len(rows)
        w = 100.0 * sum(x["outcome"] == "win" for x in rows) / m
        l = 100.0 * sum(x["outcome"] == "loss" for x in rows) / m
        tr = 100.0 * sum(x["outcome"] == "trade" for x in rows) / m
        dr = 100.0 * sum(x["outcome"] == "draw" for x in rows) / m
        sh = sum(x["b_shots"] for x in rows) / m
        sr = [v for x in rows for v in x["b_shot_ranges"]]
        snm = sum(sr) / max(1, len(sr))
        mr = sum(x["min_range_nm"] for x in rows) / m
        ob = sum(x["oob"] == "blue_oob" for x in rows)
        print(f"{name:<24} | {w:5.1f} | {l:5.1f} | {tr:5.1f} | {dr:5.1f} | {sh:4.2f} | {snm:5.1f} | {mr:5.1f} | {ob:3d}")

    # sn_skate_disciplined'a karşı kırılabilirlik (Kapı 3)
    print("\n--- Kapi 3: sn_skate_disciplined (Kirmizi) Karsisinda Temiz Win% ---")
    best_vs_skate = 0.0
    best_vs_skate_name = ""
    for name in names:
        rows = [r for r in matrix_rows if r["blue"] == name and r["red"] == "sn_skate_disciplined"]
        m = len(rows)
        w = 100.0 * sum(x["outcome"] == "win" for x in rows) / max(1, m)
        l = 100.0 * sum(x["outcome"] == "loss" for x in rows) / max(1, m)
        tr = 100.0 * sum(x["outcome"] == "trade" for x in rows) / max(1, m)
        dr = 100.0 * sum(x["outcome"] == "draw" for x in rows) / max(1, m)
        print(f"  {name:<24} -> W:{w:5.1f}%  L:{l:5.1f}%  T:{tr:5.1f}%  D:{dr:5.1f}%")
        if name != "sn_skate_disciplined" and w > best_vs_skate:
            best_vs_skate = w
            best_vs_skate_name = name

    # Spam probu (Kapı 2)
    n_sp = len(spam_rows)
    sp_win = 100.0 * sum(r["outcome"] == "win" for r in spam_rows) / max(1, n_sp)
    sp_loss = 100.0 * sum(r["outcome"] == "loss" for r in spam_rows) / max(1, n_sp)
    sp_trade = 100.0 * sum(r["outcome"] == "trade" for r in spam_rows) / max(1, n_sp)
    sp_draw = 100.0 * sum(r["outcome"] == "draw" for r in spam_rows) / max(1, n_sp)
    sp_sr = [v for r in spam_rows for v in r["b_shot_ranges"]]
    sp_snm = sum(sp_sr) / max(1, len(sp_sr))
    print(f"\n--- Kapi 2: spam_38nm_skate Probu ({n_sp} mac, ort. atis={sp_snm:.1f} NM) ---")
    print(f"  W:{sp_win:5.1f}%  L:{sp_loss:5.1f}%  T:{sp_trade:5.1f}%  D:{sp_draw:5.1f}%")

    # Kapı Sonuçları
    g1 = (draw_pct <= 35.0) and (clean_kill_pct >= 40.0) and (trade_pct <= 20.0)
    g2 = sp_win <= 5.0
    g3 = best_vs_skate >= 35.0
    print("\n=== YANLISLAMA KAPI OZETI ===")
    print(f"  Kapi 1 (Draw<=35, CleanKill>=40, Trade<=20): {'GECTI' if g1 else 'KALDI'}  (Draw={draw_pct:.1f}%, Clean={clean_kill_pct:.1f}%, Trade={trade_pct:.1f}%)")
    print(f"  Kapi 2 (spam_38nm Win<=5%)                 : {'GECTI' if g2 else 'KALDI'}  (spam Win={sp_win:.1f}%)")
    print(f"  Kapi 3 (vs sn_skate_disciplined Win>=35%)  : {'GECTI' if g3 else 'KALDI'}  (en iyi: {best_vs_skate_name} {best_vs_skate:.1f}%)")
    return g1 and g2 and g3


def main():
    p = argparse.ArgumentParser(description="v6.1 Sensor-Yerel Pilot Yanlislama Turnuvasi")
    p.add_argument("--arena-nm", type=float, default=65.0)
    p.add_argument("--duration-s", type=float, default=540.0)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--jitter", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--range-lo", type=float, default=50.0)
    p.add_argument("--range-hi", type=float, default=60.0)
    args = p.parse_args()
    run_tournament(args.arena_nm, args.duration_s, args.seeds, args.jitter, args.workers, args.range_lo, args.range_hi)


if __name__ == "__main__":
    main()
