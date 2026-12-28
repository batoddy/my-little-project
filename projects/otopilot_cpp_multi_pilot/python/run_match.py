"""Tek komutla iki C++ multi-pilot'u bvr-sim uzerinde yaristirip BVR-Viewer icin recordings/ altina kaydeder.

Kullanim (workspace-sade klasorunden):
    .venv/Scripts/python.exe projects/otopilot_cpp_multi_pilot/python/run_match.py ^
        --blue standart_skate --red banzai --altitude 6000 --range 50 --name deneme_6km
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "packages" / "bvr-sim"))
sys.path.insert(0, str(ROOT / "python"))

from multi_pilot_controller import MultiPilotController, list_presets
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY, load_scenario
from simulator.session import PROTOCOL_VERSION, Session


def main():
    presets = list_presets()
    parser = argparse.ArgumentParser(description="Iki multi-pilot C++ ajanini kaydederek yaristir.")
    parser.add_argument("--blue", default="standart_skate", choices=presets, help="Mavi pilot tipi.")
    parser.add_argument("--red", default="banzai", choices=presets, help="Kirmizi pilot tipi.")
    parser.add_argument("--altitude", type=float, default=10000.0, help="Baslangic irtifasi, MSL metre (orn. 6000, 8000, 10000).")
    parser.add_argument("--range", type=float, default=50.0, help="Baslangic mesafesi, NM.")
    parser.add_argument("--duration", type=float, default=600.0, help="Azami ucus suresi, s.")
    parser.add_argument("--ammo", type=int, default=4, help="Her ucaktaki AIM-120C5 adedi.")
    parser.add_argument("--3d", dest="is_3d", action="store_true", help="3D zarf (AB + 6g + dalis); verilmezse 2D ajan_v5 zarfi.")
    parser.add_argument("--seed-blue", type=int, default=1, help="Mavi tohum (0 = sabit varsayilan).")
    parser.add_argument("--seed-red", type=int, default=2, help="Kirmizi tohum (0 = sabit varsayilan).")
    parser.add_argument("--jitter-blue", type=float, default=0.0, help="Mavi esik jitter orani (BC ogretmeni icin 0.0).")
    parser.add_argument("--jitter-red", type=float, default=0.0, help="Kirmizi esik jitter orani (orn. 0.08).")
    parser.add_argument("--name", default=None, help="Kayit klasoru adi (recordings/<name>); yoksa otomatik.")
    args = parser.parse_args()

    is_2d = not args.is_3d
    mode_tag = "2d" if is_2d else "3d"
    rec_name = args.name or f"{args.blue}_vs_{args.red}_{int(args.altitude)}m_{mode_tag}"

    scenario = copy.deepcopy(load_scenario())
    scenario["world"]["duration_s"] = args.duration
    scenario["world"]["sleep_s"] = 0.0
    scenario["agents"]["blue"]["ammo"] = {"aim120c5": args.ammo}
    scenario["agents"]["red"]["ammo"] = {"aim120c5": args.ammo}
    scenario["agents"]["blue"]["throttle"] = 0.45
    scenario["agents"]["red"]["throttle"] = 0.45
    scenario["agents"]["blue"]["spawn"].update(lat=59.0, long=18.0, alt=args.altitude, vel=300.0, heading=0.0)
    scenario["agents"]["red"]["spawn"].update(
        lat=59.0 + args.range / 60.0, long=18.0, alt=args.altitude, vel=300.0, heading=180.0
    )

    ctrl_blue = MultiPilotController("blue", preset=args.blue, is_2d=is_2d, seed=args.seed_blue, jitter_pct=args.jitter_blue)
    ctrl_red = MultiPilotController("red", preset=args.red, is_2d=is_2d, seed=args.seed_red, jitter_pct=args.jitter_red)

    with Recorder(RECORDINGS_DIRECTORY, scenario=scenario, name=rec_name, protocol=PROTOCOL_VERSION) as recorder:
        print(f"Kayit: {recorder.directory}", flush=True)
        print(f"Mac  : blue={args.blue} vs red={args.red} | {mode_tag.upper()} | alt={args.altitude:.0f} m | R={args.range:.0f} NM", flush=True)
        session = Session(scenario, {"blue": ctrl_blue, "red": ctrl_red}, recorder=recorder)
        session.start()
        while not session.is_over:
            session.step()
        b_hp = float(session.packets["blue"]["own"]["health"])
        r_hp = float(session.packets["red"]["own"]["health"])
        b_shots = sum(1 for w in session.packets["blue"]["weapons"] if w["state"] != "ready")
        r_shots = sum(1 for w in session.packets["red"]["weapons"] if w["state"] != "ready")
        duration = session.time_s
        session.finish()

    if b_hp > 0 and r_hp <= 0:
        outcome = "MAVI KAZANDI"
    elif r_hp > 0 and b_hp <= 0:
        outcome = "KIRMIZI KAZANDI"
    elif b_hp <= 0 and r_hp <= 0:
        outcome = "TAKAS"
    else:
        outcome = "SURE DOLDU (BERABERE)"

    print(f"Sonuc: {outcome} | sure={duration:.1f} s | atis: mavi={b_shots}, kirmizi={r_shots}", flush=True)


if __name__ == "__main__":
    main()
