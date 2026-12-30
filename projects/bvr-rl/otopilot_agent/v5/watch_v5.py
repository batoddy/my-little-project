"""Tek mac BVR-Viewer kayit araci (ajan_v5.0 model vs C++ veya model vs model).

Mavi veya Kirmizi icin:
  - .zip dosya yolu -> V5ModelController (Mavi modelse BVR-Viewer 'Ajan' karar paneli dahil!)
  - cpp:<preset>    -> C++ 2D otopilot (standart_skate, kisa_skate, banzai, uzun_skate, flank_notcher, tuzak_kacan)

Kullanim (workspace-sade klasorunden):
  .\\.venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\v5\\watch_v5.py `
      --blue ajanlar\\ajan_v5\\models\\iosm\\iosm_standart_skate_ep25.zip `
      --red cpp:banzai --name izle_standart25_vs_banzai
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[4]
MULTI_PILOT_PY = WORKSPACE / "projects" / "otopilot_cpp_multi_pilot" / "python"
if str(MULTI_PILOT_PY) not in sys.path:
    sys.path.insert(0, str(MULTI_PILOT_PY))

from multi_pilot_controller import MultiPilotController
from otopilot_agent.v5.model_controller import V5ModelController
from otopilot_agent.v5.scenarios import EXAM_GEOMETRIES_10, build_scenario
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.session import PROTOCOL_VERSION, Session


def _build_side(side: str, spec: str, seed: int, insights: bool):
    if spec.startswith("cpp:"):
        preset = spec.split(":", 1)[1]
        return MultiPilotController(side, preset=preset, is_2d=True, seed=seed, jitter_pct=0.0)
    p = Path(spec)
    if not p.is_file():
        raise SystemExit(f"HATA: Model bulunamadi: {p}")
    return V5ModelController(side, p, deterministic=True, record_insights=insights)


def main():
    parser = argparse.ArgumentParser(description="Tek mac BVR-Viewer kaydi (model vs C++ veya model vs model).")
    parser.add_argument("--blue", type=str, required=True, help="Mavi: .zip yolu veya cpp:<preset>.")
    parser.add_argument("--red", type=str, required=True, help="Kirmizi: .zip yolu veya cpp:<preset>.")
    parser.add_argument("--geom", type=int, default=0, choices=range(len(EXAM_GEOMETRIES_10)), help="Sabit 10 km geometri indeksi (0..9).")
    parser.add_argument("--name", type=str, default=None, help="recordings/ altindaki kayit adi.")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    geom = EXAM_GEOMETRIES_10[args.geom]
    sc = build_scenario(geom)
    ctrl_b = _build_side("blue", args.blue, args.seed, insights=True)
    ctrl_r = _build_side("red", args.red, args.seed + 100, insights=False)

    b_tag = args.blue.split(":", 1)[1] if args.blue.startswith("cpp:") else Path(args.blue).stem
    r_tag = args.red.split(":", 1)[1] if args.red.startswith("cpp:") else Path(args.red).stem
    rec_name = args.name or f"izle_{b_tag}_vs_{r_tag}_{geom.tag}"

    rec_root = Path(RECORDINGS_DIRECTORY) / "ajan_v5" / "karsilastirma"
    rec_root.mkdir(parents=True, exist_ok=True)
    with Recorder(rec_root, scenario=sc, name=rec_name, protocol=PROTOCOL_VERSION) as rec:
        sess = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=rec)
        sess.start()
        while not sess.is_over:
            sess.step()
        b_hp = float(sess.packets["blue"]["own"]["health"])
        r_hp = float(sess.packets["red"]["own"]["health"])
        b_shots = sum(1 for w in sess.packets["blue"]["weapons"] if w["state"] != "ready")
        r_shots = sum(1 for w in sess.packets["red"]["weapons"] if w["state"] != "ready")
        t_end = float(sess.time_s)
        sess.finish()

    sonuc = "MAVI KAZANDI" if (b_hp > 0 and r_hp <= 0) else ("TAKAS" if (b_hp <= 0 and r_hp <= 0) else ("KIRMIZI KAZANDI" if b_hp <= 0 else "BERABERE"))
    print(f"Sonuc: {sonuc} | Sure: {t_end:.1f}s | Atis (Mavi/Kirmizi): {b_shots}/{r_shots}")
    print(f"BVR-Viewer kaydi: {rec_root / rec_name}")


if __name__ == "__main__":
    main()
