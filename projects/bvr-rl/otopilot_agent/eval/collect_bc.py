r"""Moduler BC veri toplayici: secilen C++ ogretmeninin kuantize (v5 tam-1 129 veya v6 tam-2-sensor 100)
kararlarini 6 C++ rakibine karsi toplayip .npz (obs, actions, can_fire, episode_starts) olarak kaydeder.

Ornek kullanim (workspace-sade klasorunden):
  # v6 sensorlu ana ajan (config.yaml uzerinden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\collect_bc.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml --teacher standart_skate --episodes 1500 --dart 0.08 `
      --workers 12 --out ajanlar\ajan_v6\bc_data\main_standart_skate.npz

  # v6 6'li sensorlu IOSM veri setlerinin tamami:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\collect_bc.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml --all-iosm --episodes 300 --dart 0.0 `
      --workers 12 --out-dir ajanlar\ajan_v6\bc_data
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from otopilot_agent.env.config import load_agent_config
from otopilot_agent.env.scenarios import (
    ALTITUDE_2D_M,
    AMMO_COUNT,
    CPP_PRESETS,
    DURATION_S,
    build_scenario,
    classify_outcome,
    is_both_winchester,
    make_cpp_controller,
    sample_train_geometry,
)
from otopilot_agent.eval.quantize_cpp import QuantizedCppController
from simulator.session import Session


def _collect_one_episode(args):
    (
        teacher_preset,
        ep_idx,
        dart_prob,
        red_jitter,
        base_seed,
        sensors,
        sensor_config,
        dead_reckon_max_s,
        range_nm,
        duration_s,
        ammo,
        altitude_m,
    ) = args
    rng = random.Random(base_seed + ep_idx * 97)
    spec = sample_train_geometry(rng, range_nm=range_nm)
    red_preset = CPP_PRESETS[ep_idx % len(CPP_PRESETS)]
    sc = build_scenario(
        spec,
        duration_s=duration_s,
        ammo=ammo,
        sensors=sensors,
        sensor_config=sensor_config,
        altitude_m=altitude_m,
    )

    ctrl_b = QuantizedCppController(
        "blue",
        preset=teacher_preset,
        is_2d=True,
        seed=base_seed + ep_idx * 13 + 1,
        jitter_pct=0.0,
        dart_noise_prob=dart_prob,
        dart_seed=base_seed + ep_idx * 17 + 7,
        collect_transitions=True,
        duration_s=duration_s,
        sensors=sensors,
        dead_reckon_max_s=dead_reckon_max_s,
    )
    ctrl_r = make_cpp_controller(
        "red",
        preset=red_preset,
        is_2d=True,
        seed=base_seed + ep_idx * 29 + 3,
        jitter_pct=red_jitter,
    )
    session = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=None)
    session.start()
    while not session.is_over:
        session.step()
        if is_both_winchester(session.packets):
            break
    b_hp = float(session.packets["blue"]["own"]["health"])
    r_hp = float(session.packets["red"]["own"]["health"])
    session.finish()

    if not ctrl_b.transitions:
        return None
    obs = np.stack([t[0] for t in ctrl_b.transitions], axis=0).astype(np.float32)
    acts = np.stack([t[1] for t in ctrl_b.transitions], axis=0).astype(np.int64)
    can_fire = np.array([t[2] for t in ctrl_b.transitions], dtype=bool)
    ep_starts = np.zeros(len(obs), dtype=bool)
    ep_starts[0] = True
    outcome = classify_outcome(b_hp, r_hp)
    return obs, acts, can_fire, ep_starts, outcome


def collect_dataset(
    teacher: str,
    episodes: int,
    out_path: Path,
    dart: float,
    red_jitter: float,
    workers: int,
    seed: int,
    *,
    sensors: bool = False,
    sensor_config: dict | None = None,
    dead_reckon_max_s: float = 30.0,
    range_nm: tuple[float, float] = (50.0, 90.0),
    duration_s: float = DURATION_S,
    ammo: int = AMMO_COUNT,
    altitude_m: float = ALTITUDE_2D_M,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [
        (teacher, i, dart, red_jitter, seed, sensors, sensor_config, dead_reckon_max_s, range_nm, duration_s, ammo, altitude_m)
        for i in range(episodes)
    ]
    t0 = time.time()
    mode_tag = f"sensorlu({range_nm[0]:.0f}-{range_nm[1]:.0f}NM)" if sensors else f"tam-bilgi({range_nm[0]:.0f}-{range_nm[1]:.0f}NM)"
    print(f"[BC Veri] ogretmen={teacher} | {mode_tag} | {episodes} ucus | DART={dart:.2f} | red_jitter={red_jitter:.2f} -> {out_path}", flush=True)

    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    cf_chunks: list[np.ndarray] = []
    es_chunks: list[np.ndarray] = []
    outcomes = {"win": 0, "loss": 0, "trade": 0, "draw": 0}
    report_every = max(1, episodes // 10)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_collect_one_episode, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res is not None:
                o, a, cf, es, oc = res
                obs_chunks.append(o)
                act_chunks.append(a)
                cf_chunks.append(cf)
                es_chunks.append(es)
                outcomes[oc] += 1
            if done % report_every == 0 or done == episodes:
                total_steps = sum(len(x) for x in obs_chunks)
                print(
                    f"  [{done:4d}/{episodes}] {total_steps:,} karar | W:{outcomes['win']} L:{outcomes['loss']} T:{outcomes['trade']} D:{outcomes['draw']} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    all_obs = np.concatenate(obs_chunks, axis=0)
    all_acts = np.concatenate(act_chunks, axis=0)
    all_cf = np.concatenate(cf_chunks, axis=0)
    all_es = np.concatenate(es_chunks, axis=0)
    unlocked_count = int(all_cf.sum())
    fire_pos = int(((all_acts[:, 2] == 1) & all_cf).sum())

    meta = {
        "teacher": teacher,
        "sensors": bool(sensors),
        "range_nm": list(range_nm),
        "episodes": episodes,
        "transitions": int(len(all_obs)),
        "obs_dim": int(all_obs.shape[1]),
        "dart_noise_prob": dart,
        "red_jitter": red_jitter,
        "seed": seed,
        "outcomes": outcomes,
        "unlocked_steps": unlocked_count,
        "fire_positive_steps": fire_pos,
        "fire_positive_rate_unlocked": round(fire_pos / max(1, unlocked_count), 4),
    }
    np.savez_compressed(
        out_path,
        obs=all_obs,
        actions=all_acts,
        can_fire=all_cf,
        episode_starts=all_es,
        meta_json=np.array(json.dumps(meta)),
    )
    print(
        f"  Kaydedildi: {out_path} ({len(all_obs):,} karar, dim={all_obs.shape[1]}, tetik_acik={unlocked_count:,}, ates_1={fire_pos:,} [{100*meta['fire_positive_rate_unlocked']:.1f}%])\n",
        flush=True,
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Moduler BC veri toplayici (v5 tam-bilgi ve v6 sensorlu).")
    parser.add_argument("--config", type=Path, default=None, help="Yapilandirma YAML dosyasi (orn. ajanlar/ajan_v6/v6.0/config.yaml).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--teacher", choices=CPP_PRESETS, help="Tek ogretmen pilot tipi.")
    group.add_argument("--all-iosm", action="store_true", help="6 C++ pilotunun tamamindan ayri IOSM veri seti topla.")
    parser.add_argument("--episodes", type=int, default=300, help="Ogretmen basina ucus sayisi.")
    parser.add_argument("--dart", type=float, default=0.0, help="DART eylem gurultusu olasiligi (ana ogretmen: 0.08, IOSM: 0.0).")
    parser.add_argument("--red-jitter", type=float, default=None, help="Kirmizi rakiplerin esik jitter orani.")
    parser.add_argument("--workers", type=int, default=12, help="Paralel isci sayisi.")
    parser.add_argument("--seed", type=int, default=1000, help="Baslangic tohumu.")
    parser.add_argument("--out", type=Path, default=None, help="Tek ogretmen icin cikti .npz yolu.")
    parser.add_argument("--out-dir", type=Path, default=None, help="--all-iosm icin cikti klasoru.")
    args = parser.parse_args()

    sensors = False
    sensor_config = None
    dead_reckon_max_s = 30.0
    range_nm = (50.0, 90.0)
    duration_s = DURATION_S
    ammo = AMMO_COUNT
    altitude_m = ALTITUDE_2D_M
    red_jitter = 0.08
    default_out_dir = Path("ajanlar/ajan_v5/bc_data")

    if args.config is not None:
        cfg = load_agent_config(args.config)
        sensors = cfg.ortam.gercekci_sensorler
        sensor_config = cfg.sensorler.to_sim_world_dict() if sensors else None
        dead_reckon_max_s = cfg.sensorler.radar_kaybi_ongoru_siniri_sn
        range_nm = cfg.ortam.baslangic_menzili_nm
        duration_s = cfg.ortam.azami_ucus_suresi_sn
        ammo = cfg.ortam.fuze_adedi
        altitude_m = cfg.ortam.sabit_irtifa_m
        red_jitter = cfg.rakipler.cpp_esik_gurultusu_jitter
        default_out_dir = cfg.kosu_klasoru.parent / "bc_data"

    if args.red_jitter is not None:
        red_jitter = args.red_jitter
    out_dir = args.out_dir or default_out_dir

    common_kw = dict(
        dart=args.dart,
        red_jitter=red_jitter,
        workers=args.workers,
        sensors=sensors,
        sensor_config=sensor_config,
        dead_reckon_max_s=dead_reckon_max_s,
        range_nm=range_nm,
        duration_s=duration_s,
        ammo=ammo,
        altitude_m=altitude_m,
    )
    if args.all_iosm:
        for idx, preset in enumerate(CPP_PRESETS):
            collect_dataset(preset, args.episodes, out_dir / f"iosm_{preset}.npz", seed=args.seed + idx * 10000, **common_kw)
    else:
        out_path = args.out or (out_dir / f"bc_{args.teacher}.npz")
        collect_dataset(args.teacher, args.episodes, out_path, seed=args.seed, **common_kw)


if __name__ == "__main__":
    main()
