"""ajan_v5.0 Elo Lig ve IOSM Merdiven Kalite Kontrol Araci.

Iki mod sunar:
  1) --mode iosm-check : BC egitiminden hemen sonra, PPO'ya gecmeden once 18 IOSM
     modelinin (6 pilot x ep3/ep10/ep25) gercekten zayif->orta->guclu merdiveni
     olusturup olusturmadigini hizli capa maclariyla (~2 dk) olcer ve Elo cikarir.
  2) --mode league     : Asama 3 sirasinda/sonrasinda secilen checkpoint'leri
     (bc_init, 500k, 1M, ..., 3M) + 6 C++ (+ opsiyonel IOSM) birbiriyle mac
     yaptirip tam Elo siralamasi ve ikili W-L-T-D tablosu uretir.

Kullanim (workspace-sade klasorunden):
  # 1) BC sonrasi IOSM merdiven kontrolu
  .\\.venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\v5\\elo_v5.py `
      --mode iosm-check --bc-model ajanlar\\ajan_v5\\models\\bc_init.zip `
      --iosm-dir ajanlar\\ajan_v5\\models\\iosm --workers 12

  # 2) Asama 3 / Final lig Elo
  .\\.venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\v5\\elo_v5.py `
      --mode league --models ajanlar\\ajan_v5\\models\\bc_init.zip ajanlar\\ajan_v5\\runs\\v5_0\\checkpoints\\*.zip `
      --workers 12
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from otopilot_agent.env.config import SensorSettings, load_agent_config
from otopilot_agent.eval.model_controller import STRAIGHT_INDEX, V5ModelController, is_recurrent_model
from otopilot_agent.env.scenarios import (
    CPP_PRESETS,
    build_scenario,
    classify_outcome,
    count_shots,
    exam_geometries,
    is_both_winchester,
    make_cpp_controller,
)
from simulator.session import Session

IOSM_RE = re.compile(r"^iosm_(.+)_ep(\d+)$")


def _make_controller(side: str, spec: dict, seed: int):
    if spec["kind"] == "cpp":
        return make_cpp_controller(side, preset=spec["target"], is_2d=True, seed=seed, jitter_pct=0.0)
    return V5ModelController(side, spec["target"], deterministic=True, record_insights=False)


def _init_worker() -> None:
    torch.set_num_threads(1)


def _run_elo_match(task):
    if len(task) == 7:
        blue_spec, red_spec, geom_spec, seed_b, seed_r, sensors, sensor_cfg = task
    else:
        blue_spec, red_spec, geom_spec, seed_b, seed_r = task
        sensors, sensor_cfg = False, None
    sc = build_scenario(geom_spec, sensors=sensors, sensor_config=sensor_cfg)
    ctrl_b = _make_controller("blue", blue_spec, seed_b)
    ctrl_r = _make_controller("red", red_spec, seed_r)
    sess = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=None)
    sess.start()
    while not sess.is_over:
        sess.step()
        if is_both_winchester(sess.packets):
            break
    b_hp = float(sess.packets["blue"]["own"]["health"])
    r_hp = float(sess.packets["red"]["own"]["health"])
    b_shots = count_shots(sess.packets["blue"])
    r_shots = count_shots(sess.packets["red"])
    t_end = float(sess.time_s)
    sess.finish()

    b_out = classify_outcome(b_hp, r_hp)
    r_out = {"win": "loss", "loss": "win", "trade": "trade", "draw": "draw"}[b_out]
    score_b = {"win": 1.0, "loss": 0.0, "trade": 0.5, "draw": 0.5}[b_out]

    def _straight_pct(ctrl):
        if isinstance(ctrl, V5ModelController):
            tot = max(1, sum(ctrl.action_counter.values()))
            return 100.0 * ctrl.action_counter[STRAIGHT_INDEX] / tot
        return None

    return {
        "blue": blue_spec["name"],
        "red": red_spec["name"],
        "geom": geom_spec.tag,
        "b_out": b_out,
        "r_out": r_out,
        "score_b": score_b,
        "b_shots": b_shots,
        "r_shots": r_shots,
        "b_straight": _straight_pct(ctrl_b),
        "r_straight": _straight_pct(ctrl_r),
        "time_s": t_end,
    }


def solve_elo(
    names: list[str],
    results: list[dict],
    *,
    anchor_name: str = "cpp:standart_skate",
    anchor_rating: float = 1500.0,
    prior_strength: float = 0.08,
    iters: int = 400,
) -> dict[str, float]:
    """Duzenlilestirilmis Bradley-Terry / Lojistik MLE Elo cozucu.

    Seyrek (capa tabanli) veya tam lig maclarindan tutarli Elo puanlari uretir.
    Kucuk Gaussian onsel (prior_strength) %100/%0 skorlarda sonsuza kacmayi onler.
    """
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    if k == 0:
        return {}
    theta = [0.0] * k  # log-odds olcegi; Elo = 1500 + (400 / ln(10)) * theta
    scale = 400.0 / math.log(10.0)
    lr = 0.15

    pairs = [(idx[r["blue"]], idx[r["red"]], float(r["score_b"])) for r in results if r["blue"] in idx and r["red"] in idx]
    if not pairs:
        return {n: anchor_rating for n in names}

    for _ in range(iters):
        grad = [-prior_strength * t for t in theta]
        hess = [prior_strength] * k
        for i, j, s in pairs:
            diff = max(-15.0, min(15.0, theta[i] - theta[j]))
            p = 1.0 / (1.0 + math.exp(-diff))
            g = s - p
            w = p * (1.0 - p)
            grad[i] += g
            grad[j] -= g
            hess[i] += w
            hess[j] += w
        for i in range(k):
            step = grad[i] / max(1e-6, hess[i])
            theta[i] += lr * max(-2.0, min(2.0, step))
        mean_t = sum(theta) / k
        theta = [t - mean_t for t in theta]

    raw = {n: anchor_rating + scale * theta[i] for i, n in enumerate(names)}
    if anchor_name in raw:
        shift = anchor_rating - raw[anchor_name]
        raw = {n: v + shift for n, v in raw.items()}
    return {n: round(v, 1) for n, v in raw.items()}


def _aggregate_stats(names: list[str], results: list[dict]) -> dict[str, dict]:
    stats = {
        n: {"games": 0, "w": 0, "l": 0, "t": 0, "d": 0, "shots": 0, "straight_vals": []}
        for n in names
    }
    for r in results:
        for side, out_key, sh_key, st_key in (("blue", "b_out", "b_shots", "b_straight"), ("red", "r_out", "r_shots", "r_straight")):
            n = r[side]
            if n not in stats:
                continue
            s = stats[n]
            s["games"] += 1
            o = r[out_key]
            if o == "win":
                s["w"] += 1
            elif o == "loss":
                s["l"] += 1
            elif o == "trade":
                s["t"] += 1
            else:
                s["d"] += 1
            s["shots"] += int(r[sh_key])
            if r[st_key] is not None:
                s["straight_vals"].append(float(r[st_key]))
    return stats


def _pair_record(results: list[dict], a: str, b: str) -> tuple[int, int, int, int]:
    w = l = t = d = 0
    for r in results:
        if r["blue"] == a and r["red"] == b:
            o = r["b_out"]
        elif r["blue"] == b and r["red"] == a:
            o = r["r_out"]
        else:
            continue
        if o == "win":
            w += 1
        elif o == "loss":
            l += 1
        elif o == "trade":
            t += 1
        else:
            d += 1
    return w, l, t, d


def _discover_iosm(iosm_dir: Path) -> list[dict]:
    found = []
    if not iosm_dir.is_dir():
        return found
    for p in sorted(iosm_dir.glob("iosm_*.zip")):
        m = IOSM_RE.match(p.stem)
        if not m:
            continue
        arch, ep = m.group(1), int(m.group(2))
        found.append({"name": p.stem, "kind": "model", "target": str(p), "arch": arch, "ep": ep})
    found.sort(key=lambda x: (CPP_PRESETS.index(x["arch"]) if x["arch"] in CPP_PRESETS else 99, x["ep"]))
    return found


def _format_iosm_report(
    iosm_list: list[dict],
    all_specs: list[dict],
    results: list[dict],
    elos: dict[str, float],
    bc_name: str | None,
) -> str:
    stats = _aggregate_stats([s["name"] for s in all_specs], results)
    lines = ["=== IOSM MERDIVEN & KALITE KONTROLU (10 km, 2D, jitter=0) ==="]
    hdr = f"{'Pilot / Ep':24s} | {'Elo':>6s} | {'Mac':>3s} | {'Gal%':>5s} | {'Mag%':>5s} | {'Ber%':>5s} | {'Atis':>4s} | {'Duz%':>5s} | {'vs bc_init':>10s} | Durum"
    lines.append(hdr)
    lines.append("-" * len(hdr))

    by_arch = defaultdict(list)
    for item in iosm_list:
        by_arch[item["arch"]].append(item)

    for arch in CPP_PRESETS:
        items = by_arch.get(arch, [])
        if not items:
            continue
        for it in items:
            n = it["name"]
            st = stats[n]
            g = max(1, st["games"])
            win_p = 100.0 * st["w"] / g
            loss_p = 100.0 * st["l"] / g
            draw_p = 100.0 * st["d"] / g
            shots = st["shots"] / g
            duz = sum(st["straight_vals"]) / len(st["straight_vals"]) if st["straight_vals"] else 0.0
            vs_bc = "---"
            if bc_name:
                w, l, t, d = _pair_record(results, n, bc_name)
                vs_bc = f"{w}-{l}-{t}-{d}"
            # Hizli saglik bayragi
            flags = []
            if shots < 0.3:
                flags.append("ATES YOK")
            if loss_p >= 90.0:
                flags.append("COK ZAYIF")
            elif draw_p >= 95.0 and it["ep"] <= 5:
                flags.append("EP-DUSUK AMA BERABERE")
            durum = ", ".join(flags) if flags else "OK"
            lines.append(
                f"{n:24s} | {elos[n]:6.1f} | {st['games']:3d} | {win_p:5.1f} | {loss_p:5.1f} | {draw_p:5.1f} | {shots:4.2f} | {duz:5.1f} | {vs_bc:>10s} | {durum}"
            )
        lines.append("-" * len(hdr))

    lines.append("\n=== GENEL ELO SIRALAMASI (capa: cpp:standart_skate = 1500.0) ===")
    lines.append(f"{'Sira':>4s} | {'Ajan':26s} | {'Elo':>6s} | {'Mac':>3s} | {'W-L-T-D':>13s} | {'Atis':>4s}")
    lines.append("-" * 72)
    ranked = sorted([s["name"] for s in all_specs], key=lambda x: elos[x], reverse=True)
    for rank, n in enumerate(ranked, 1):
        st = stats[n]
        g = max(1, st["games"])
        wltd = f"{st['w']}-{st['l']}-{st['t']}-{st['d']}"
        lines.append(f"{rank:4d} | {n:26s} | {elos[n]:6.1f} | {st['games']:3d} | {wltd:>13s} | {st['shots']/g:4.2f}")
    return "\n".join(lines)


def _format_league_report(specs: list[dict], results: list[dict], elos: dict[str, float]) -> str:
    names = [s["name"] for s in specs]
    stats = _aggregate_stats(names, results)
    ranked = sorted(names, key=lambda x: elos[x], reverse=True)

    lines = ["=== AJAN v5.0 ELO LIG SIRALAMASI (capa: cpp:standart_skate = 1500.0) ==="]
    lines.append(f"{'Sira':>4s} | {'Ajan':26s} | {'Elo':>6s} | {'Mac':>3s} | {'Gal%':>5s} | {'Hay%':>5s} | {'W-L-T-D':>13s} | {'Atis':>4s}")
    lines.append("-" * 86)
    for rank, n in enumerate(ranked, 1):
        st = stats[n]
        g = max(1, st["games"])
        wltd = f"{st['w']}-{st['l']}-{st['t']}-{st['d']}"
        lines.append(
            f"{rank:4d} | {n:26s} | {elos[n]:6.1f} | {st['games']:3d} | {100.0*st['w']/g:5.1f} | "
            f"{100.0*(st['w']+st['d'])/g:5.1f} | {wltd:>13s} | {st['shots']/g:4.2f}"
        )

    lines.append("\n=== IKILI KARSILASMA MATRISI (Satir vs Sutun; W-L-T-D) ===")
    col_w = 11
    header = " " * 22 + "".join(f"{n[:10]:>{col_w}s}" for n in ranked)
    lines.append(header)
    for a in ranked:
        row = f"{a[:21]:22s}"
        for b in ranked:
            if a == b:
                row += f"{'---':>{col_w}s}"
            else:
                w, l, t, d = _pair_record(results, a, b)
                row += f"{f'{w}-{l}-{t}-{d}':>{col_w}s}"
        lines.append(row)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Elo Lig & IOSM Merdiven Kalite Kontrolu (v5 ve v6).")
    parser.add_argument("--config", type=Path, default=None, help="Opsiyonel yapilandirma YAML dosyasi.")
    parser.add_argument("--mode", choices=["iosm-check", "league"], required=True)
    parser.add_argument("--bc-model", type=Path, default=None, help="iosm-check modunda referans bc_init.zip.")
    parser.add_argument("--iosm-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="*", default=[], help="league modunda .zip yollari veya glob deseni.")
    parser.add_argument("--no-cpp", action="store_true", help="league modunda 6 C++ pilotunu haric tut.")
    parser.add_argument("--include-iosm-mid", action="store_true", help="league modunda 6 IOSM-ep10 rakibini dahil et.")
    parser.add_argument("--geoms", type=int, default=2, choices=[1, 2, 3, 4, 5], help="Eslesme basina geometri sayisi.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_agent_config(args.config) if args.config else None
    iosm_dir = args.iosm_dir or (cfg.iosm_klasoru if cfg else Path("ajanlar/ajan_v5/models/iosm"))
    sensors = bool(cfg.ortam.gercekci_sensorler) if cfg else False
    if not sensors:
        probe = args.bc_model or next(iter(sorted(iosm_dir.glob("iosm_*.zip"))), None)
        if probe and Path(probe).is_file() and is_recurrent_model(probe):
            sensors = True
    sensor_cfg = (cfg.sensorler.to_sim_world_dict() if cfg else SensorSettings().to_sim_world_dict()) if sensors else None
    _, geoms_5 = exam_geometries(sensors)
    geoms = geoms_5[: args.geoms]
    tasks = []
    all_specs: list[dict] = []
    iosm_list: list[dict] = []
    bc_name: str | None = None

    if args.mode == "iosm-check":
        iosm_list = _discover_iosm(iosm_dir)
        if not iosm_list:
            raise SystemExit(f"HATA: {iosm_dir} icinde iosm_*_ep*.zip bulunamadi.")
        cpp_specs = {p: {"name": f"cpp:{p}", "kind": "cpp", "target": p} for p in CPP_PRESETS}
        anchors: dict[str, dict] = {
            "cpp:standart_skate": cpp_specs["standart_skate"],
            "cpp:banzai": cpp_specs["banzai"],
        }
        if args.bc_model and args.bc_model.is_file():
            bc_name = args.bc_model.stem
            anchors[bc_name] = {"name": bc_name, "kind": "model", "target": str(args.bc_model)}

        all_specs = list(iosm_list) + list(cpp_specs.values())
        if bc_name:
            all_specs.append(anchors[bc_name])

        seen_pairs = set()
        seed_idx = 0
        for item in iosm_list:
            opps = list(anchors.values())
            own_cpp = cpp_specs.get(item["arch"])
            if own_cpp and own_cpp["name"] not in anchors:
                opps.append(own_cpp)
            for opp in opps:
                key = tuple(sorted((item["name"], opp["name"])))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                for g_i, g in enumerate(geoms):
                    b_s, r_s = (item, opp) if (g_i % 2 == 0) else (opp, item)
                    tasks.append((b_s, r_s, g, 100 + seed_idx, 200 + seed_idx, sensors, sensor_cfg))
                    seed_idx += 1
        anchor_list = list(anchors.values())
        for i in range(len(anchor_list)):
            for j in range(i + 1, len(anchor_list)):
                for g_i, g in enumerate(geoms):
                    b_s, r_s = (anchor_list[i], anchor_list[j]) if (g_i % 2 == 0) else (anchor_list[j], anchor_list[i])
                    tasks.append((b_s, r_s, g, 500 + seed_idx, 600 + seed_idx, sensors, sensor_cfg))
                    seed_idx += 1
        default_eval_root = (cfg.kosu_klasoru.parent / "eval") if cfg else Path("ajanlar/ajan_v5/eval")
        out_dir = args.out_dir or (default_eval_root / "iosm_check")
    else:
        model_paths: list[Path] = []
        for pattern in args.models:
            matched = sorted(glob.glob(pattern))
            if matched:
                model_paths.extend(Path(m) for m in matched)
            elif Path(pattern).is_file():
                model_paths.append(Path(pattern))
        seen_p = set()
        for p in model_paths:
            rp = p.resolve()
            if rp not in seen_p:
                seen_p.add(rp)
                all_specs.append({"name": p.stem, "kind": "model", "target": str(p)})
                if not sensors and is_recurrent_model(rp):
                    sensors = True
                    sensor_cfg = SensorSettings().to_sim_world_dict()
                    _, geoms_5 = exam_geometries(True)
                    geoms = geoms_5[: args.geoms]
        if not args.no_cpp:
            for p in CPP_PRESETS:
                all_specs.append({"name": f"cpp:{p}", "kind": "cpp", "target": p})
        if args.include_iosm_mid and iosm_dir.is_dir():
            for p in CPP_PRESETS:
                mid = iosm_dir / f"iosm_{p}_ep10.zip"
                if mid.is_file():
                    all_specs.append({"name": mid.stem, "kind": "model", "target": str(mid)})
        if len(all_specs) < 2:
            raise SystemExit("HATA: Lig icin en az 2 ajan/model gerekli.")

        seed_idx = 0
        for i in range(len(all_specs)):
            for j in range(i + 1, len(all_specs)):
                for g in geoms:
                    tasks.append((all_specs[i], all_specs[j], g, 100 + seed_idx, 200 + seed_idx, sensors, sensor_cfg))
                    tasks.append((all_specs[j], all_specs[i], g, 300 + seed_idx, 400 + seed_idx, sensors, sensor_cfg))
                    seed_idx += 1
        default_eval_root = (cfg.kosu_klasoru.parent / "eval") if cfg else Path("ajanlar/ajan_v5/eval")
        out_dir = args.out_dir or (default_eval_root / "elo_league")

    print(f"Elo ({args.mode}): {len(all_specs)} ajan, {len(tasks)} mac basliyor (workers={args.workers})...", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_run_elo_match, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % max(1, min(12, len(tasks))) == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] tamamlandi ({time.time() - t0:.1f}s)", flush=True)

    elos = solve_elo([s["name"] for s in all_specs], results, anchor_name="cpp:standart_skate", anchor_rating=1500.0)
    if args.mode == "iosm-check":
        txt = _format_iosm_report(iosm_list, all_specs, results, elos, bc_name)
    else:
        txt = _format_league_report(all_specs, results, elos)

    print("\n" + txt)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "elo_ozet.txt").write_text(txt, encoding="utf-8")
    (out_dir / "elo_sonuclar.json").write_text(
        json.dumps({"mode": args.mode, "elos": elos, "matches": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nKaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
