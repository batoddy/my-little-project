"""Tek mac BVR-Viewer kayit araci (v5 MLP veya v6 GRU model vs C++ / model vs model).

Kullanim (workspace-sade klasorunden):
  .\\.venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\eval\\watch.py `
      --blue ajanlar\\ajan_v6\\models\\bc_init.zip --red cpp:banzai --name izle_v6_bc
"""
from __future__ import annotations

import argparse
from pathlib import Path

from otopilot_agent.env.config import SensorSettings, load_agent_config
from otopilot_agent.env.scenarios import (
    build_scenario,
    classify_outcome,
    count_shots,
    exam_geometries,
    is_both_winchester,
    make_cpp_controller,
)
from otopilot_agent.eval.model_controller import V5ModelController, is_recurrent_model
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.session import PROTOCOL_VERSION, Session


def _build_side(side: str, spec: str, seed: int, insights: bool):
    if spec.startswith("cpp:"):
        preset = spec.split(":", 1)[1]
        return make_cpp_controller(side, preset=preset, is_2d=True, seed=seed, jitter_pct=0.0)
    p = Path(spec)
    if not p.is_file():
        raise SystemExit(f"HATA: Model bulunamadi: {p}")
    return V5ModelController(side, p, deterministic=True, record_insights=insights)


def main():
    parser = argparse.ArgumentParser(description="Tek mac BVR-Viewer kaydi (v5 ve v6 otomatik algilanir).")
    parser.add_argument("--config", type=Path, default=None, help="Opsiyonel yapilandirma YAML dosyasi.")
    parser.add_argument("--blue", type=str, required=True, help="Mavi: .zip yolu veya cpp:<preset>.")
    parser.add_argument("--red", type=str, required=True, help="Kirmizi: .zip yolu veya cpp:<preset>.")
    parser.add_argument("--geom", type=int, default=0, choices=range(10), help="Sabit 10 km geometri indeksi (0..9).")
    parser.add_argument("--name", type=str, default=None, help="recordings/ altindaki kayit adi.")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    cfg = load_agent_config(args.config) if args.config else None
    sensors = bool(cfg.ortam.gercekci_sensorler) if cfg else False
    if not sensors:
        for side_spec in (args.blue, args.red):
            if not side_spec.startswith("cpp:") and Path(side_spec).is_file() and is_recurrent_model(side_spec):
                sensors = True
                break
    sensor_cfg = (cfg.sensorler.to_sim_world_dict() if cfg else SensorSettings().to_sim_world_dict()) if sensors else None
    geoms_10, _ = exam_geometries(sensors)
    geom = geoms_10[args.geom]
    sc = build_scenario(geom, sensors=sensors, sensor_config=sensor_cfg)
    ctrl_b = _build_side("blue", args.blue, args.seed, insights=True)
    ctrl_r = _build_side("red", args.red, args.seed + 100, insights=False)

    b_tag = args.blue.split(":", 1)[1] if args.blue.startswith("cpp:") else Path(args.blue).stem
    r_tag = args.red.split(":", 1)[1] if args.red.startswith("cpp:") else Path(args.red).stem
    rec_name = args.name or f"izle_{b_tag}_vs_{r_tag}_{geom.tag}"

    rec_group = "ajan_v6" if sensors else "ajan_v5"
    rec_root = Path(RECORDINGS_DIRECTORY) / rec_group / "karsilastirma"
    rec_root.mkdir(parents=True, exist_ok=True)
    with Recorder(rec_root, scenario=sc, name=rec_name, protocol=PROTOCOL_VERSION) as rec:
        sess = Session(sc, {"blue": ctrl_b, "red": ctrl_r}, recorder=rec)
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

    sonuc = {"win": "MAVI KAZANDI", "trade": "TAKAS", "loss": "KIRMIZI KAZANDI", "draw": "BERABERE"}[classify_outcome(b_hp, r_hp)]
    print(f"Sonuc: {sonuc} ({'sensorlu' if sensors else 'tam-bilgi'}) | Sure: {t_end:.1f}s | Atis (Mavi/Kirmizi): {b_shots}/{r_shots}")
    print(f"BVR-Viewer kaydi: {rec_root / rec_name}")


if __name__ == "__main__":
    main()
