"""Moduler BC veri toplayici: secilen C++ ogretmeninin kuantize (tam-1, 129 girdi -> [9, 3, 2])
kararlarini 6 C++ rakibine karsi toplayip .npz olarak kaydeder.

Ornek kullanim (workspace-sade klasorunden):
  # Ana ajan (standart_skate, DART %8, 1500 ucus):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\collect_bc.py `
      --teacher standart_skate --episodes 1500 --dart 0.08 --workers 12 `
      --out ajanlar\ajan_v5\bc_data\main_standart_skate.npz

  # Tek bir IOSM rakibi (orn. banzai, 300 ucus, DART 0):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\collect_bc.py `
      --teacher banzai --episodes 300 --dart 0.0 --workers 12 `
      --out ajanlar\ajan_v5\bc_data\iosm_banzai.npz

  # 6 IOSM rakibinin tamamini tek seferde topla:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\collect_bc.py `
      --all-iosm --episodes 300 --dart 0.0 --workers 12 --out-dir ajanlar\ajan_v5\bc_data
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[4]
MULTI_PILOT_PY = WORKSPACE / "projects" / "otopilot_cpp_multi_pilot" / "python"
if str(MULTI_PILOT_PY) not in sys.path:
    sys.path.insert(0, str(MULTI_PILOT_PY))

from multi_pilot_controller import MultiPilotController
from otopilot_agent.v5.quantize_cpp import QuantizedCppController
from otopilot_agent.v5.scenarios import CPP_PRESETS, build_scenario, sample_train_geometry
from simulator.session import Session


def _collect_one_episode(args):
    teacher_preset, ep_idx, dart_prob, red_jitter, base_seed = args
    rng = random.Random(base_seed + ep_idx * 97)
    spec = sample_train_geometry(rng)
    red_preset = CPP_PRESETS[ep_idx % len(CPP_PRESETS)]
    sc = build_scenario(spec)

    # Mavi ogretmen: jitter = 0.0 (tutarli!), yalniz DART eylem gurultusu opsiyonel
    ctrl_b = QuantizedCppController(
        "blue",
        preset=teacher_preset,
        is_2d=True,
        seed=base_seed + ep_idx * 13 + 1,
        jitter_pct=0.0,
        dart_noise_prob=dart_prob,
        dart_seed=base_seed + ep_idx * 17 + 7,
        collect_transitions=True,
    )
    # Kirmizi rakip: 6 C++ pilotu + jitter
    ctrl_r = MultiPilotController(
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
    b_hp = float(session.packets["blue"]["own"]["health"])
    r_hp = float(session.packets["red"]["own"]["health"])
    session.finish()

    if not ctrl_b.transitions:
        return None
    obs = np.stack([t[0] for t in ctrl_b.transitions], axis=0).astype(np.float32)
    acts = np.stack([t[1] for t in ctrl_b.transitions], axis=0).astype(np.int64)
    can_fire = np.array([t[2] for t in ctrl_b.transitions], dtype=bool)
    outcome = "win" if (b_hp > 0 and r_hp <= 0) else ("loss" if (r_hp > 0 and b_hp <= 0) else ("trade" if b_hp <= 0 else "draw"))
    return obs, acts, can_fire, outcome


def collect_dataset(
    teacher: str,
    episodes: int,
    out_path: Path,
    dart: float,
    red_jitter: float,
    workers: int,
    seed: int,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(teacher, i, dart, red_jitter, seed) for i in range(episodes)]
    t0 = time.time()
    print(f"[BC Veri] ogretmen={teacher} | {episodes} ucus | DART={dart:.2f} | red_jitter={red_jitter:.2f} -> {out_path}", flush=True)

    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    cf_chunks: list[np.ndarray] = []
    outcomes = {"win": 0, "loss": 0, "trade": 0, "draw": 0}
    report_every = max(1, episodes // 10)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_collect_one_episode, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res is not None:
                o, a, cf, oc = res
                obs_chunks.append(o)
                act_chunks.append(a)
                cf_chunks.append(cf)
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
    unlocked_count = int(all_cf.sum())
    fire_pos = int(((all_acts[:, 2] == 1) & all_cf).sum())

    meta = {
        "teacher": teacher,
        "episodes": episodes,
        "transitions": int(len(all_obs)),
        "dart_noise_prob": dart,
        "red_jitter": red_jitter,
        "seed": seed,
        "outcomes": outcomes,
        "unlocked_steps": unlocked_count,
        "fire_positive_steps": fire_pos,
        "fire_positive_rate_unlocked": round(fire_pos / max(1, unlocked_count), 4),
    }
    np.savez_compressed(out_path, obs=all_obs, actions=all_acts, can_fire=all_cf, meta_json=np.array(json.dumps(meta)))
    print(
        f"  Kaydedildi: {out_path} ({len(all_obs):,} karar, tetik_acik={unlocked_count:,}, ates_1={fire_pos:,} [{100*meta['fire_positive_rate_unlocked']:.1f}%])\n",
        flush=True,
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(description="ajan_v5.0 moduler BC veri toplayici.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--teacher", choices=CPP_PRESETS, help="Tek ogretmen pilot tipi.")
    group.add_argument("--all-iosm", action="store_true", help="6 C++ pilotunun tamamindan ayri IOSM veri seti topla.")
    parser.add_argument("--episodes", type=int, default=300, help="Ogretmen basina ucus sayisi.")
    parser.add_argument("--dart", type=float, default=0.0, help="DART eylem gurultusu olasiligi (ana ogretmen: 0.08, IOSM: 0.0).")
    parser.add_argument("--red-jitter", type=float, default=0.08, help="Kirmizi rakiplerin esik jitter orani.")
    parser.add_argument("--workers", type=int, default=12, help="Paralel isci sayisi.")
    parser.add_argument("--seed", type=int, default=1000, help="Baslangic tohumu.")
    parser.add_argument("--out", type=Path, default=None, help="Tek ogretmen icin cikti .npz yolu.")
    parser.add_argument("--out-dir", type=Path, default=Path("ajanlar/ajan_v5/bc_data"), help="--all-iosm icin cikti klasoru.")
    args = parser.parse_args()

    if args.all_iosm:
        for idx, preset in enumerate(CPP_PRESETS):
            out_path = args.out_dir / f"iosm_{preset}.npz"
            collect_dataset(preset, args.episodes, out_path, args.dart, args.red_jitter, args.workers, args.seed + idx * 10000)
    else:
        out_path = args.out or (args.out_dir / f"bc_{args.teacher}.npz")
        collect_dataset(args.teacher, args.episodes, out_path, args.dart, args.red_jitter, args.workers, args.seed)


if __name__ == "__main__":
    main()
