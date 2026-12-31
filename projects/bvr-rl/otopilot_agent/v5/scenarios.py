"""ajan_v5 (2D, sabit 10.000 m) icin sabit sinav bataryalari, egitim bolum ornekleyici ve ortak yardimcilar.

  - 60 maclik Ana Sinav      : 6 gercek C++ pilotu x 10 sabit baslangic geometrisi (10 km, 50-90 NM, jitter=0)
  - 30 maclik IOSM-Orta      : 6 IOSM-Orta BC rakibi x 5 sabit baslangic geometrisi (10 km, 50-90 NM)
  - Egitim ornekleyici       : 10 km sabit, 50-90 NM mesafe, 900 s tavan (winchester erken bitisli)
"""
from __future__ import annotations

import copy
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from simulator.scenario import load_scenario

WORKSPACE = Path(__file__).resolve().parents[4]
MULTI_PILOT_PY = WORKSPACE / "projects" / "otopilot_cpp_multi_pilot" / "python"

ALTITUDE_2D_M = 10000.0
DURATION_S = 900.0
AMMO_COUNT = 4
DECISION_TICKS = 24
FIRE_COOLDOWN_S = 10.0
FIRE_CONFIRM_STEPS = 2

CPP_PRESETS = (
    "standart_skate",
    "kisa_skate",
    "banzai",
    "uzun_skate",
    "flank_notcher",
    "tuzak_kacan",
)


def ensure_multi_pilot_path() -> None:
    """projects/otopilot_cpp_multi_pilot/python klasorunu sys.path'e tek noktadan ekler."""
    p = str(MULTI_PILOT_PY)
    if p not in sys.path:
        sys.path.insert(0, p)


def make_cpp_controller(
    side: str,
    preset: str = "standart_skate",
    *,
    is_2d: bool = True,
    seed: int = 0,
    jitter_pct: float = 0.0,
):
    ensure_multi_pilot_path()
    from multi_pilot_controller import MultiPilotController

    return MultiPilotController(side, preset=preset, is_2d=is_2d, seed=seed, jitter_pct=jitter_pct)


def make_cpp_bridge(
    preset: str = "standart_skate",
    *,
    is_2d: bool = True,
    seed: int = 0,
    jitter_pct: float = 0.0,
):
    ensure_multi_pilot_path()
    from multi_pilot_controller import MultiPilotBridge

    return MultiPilotBridge(preset=preset, is_2d=is_2d, seed=seed, jitter_pct=jitter_pct)


def classify_outcome(blue_hp: float, red_hp: float) -> str:
    """Mavi perspektifinden mac sonucu: win / loss / trade / draw."""
    if blue_hp > 0.0 and red_hp <= 0.0:
        return "win"
    if blue_hp <= 0.0 and red_hp <= 0.0:
        return "trade"
    if blue_hp <= 0.0:
        return "loss"
    return "draw"


def count_shots(packet: dict) -> int:
    """Bir ucak paketinde atilmis (ready olmayan) fuze sayisi."""
    return sum(1 for w in packet.get("weapons", ()) if w.get("state") != "ready")


def is_both_winchester(packets: dict) -> bool:
    """Iki tarafin da rafinda ve havada hic fuzesi kalmadiysa True doner."""
    for side in ("blue", "red"):
        pkt = packets.get(side)
        if not pkt:
            return False
        if any(w.get("state") in ("ready", "in_flight") for w in pkt.get("weapons", ())):
            return False
    return True


@dataclass(frozen=True)
class GeometrySpec:
    tag: str
    range_nm: float
    blue_hdg_deg: float
    red_hdg_deg: float
    blue_vel_mps: float = 300.0
    red_vel_mps: float = 300.0


# 10 sabit baslangic geometrisi: 50 / 60 / 65 / 75 / 80 / 90 NM, kafa-kafaya + sol/sag capraz + acisal avantaj/dezavantaj
EXAM_GEOMETRIES_10: tuple[GeometrySpec, ...] = (
    GeometrySpec("50nm_headon",      50.0,   0.0, 180.0, 300.0, 300.0),
    GeometrySpec("50nm_offset_r",    50.0,  20.0, 165.0, 300.0, 300.0),
    GeometrySpec("60nm_headon",      60.0,   0.0, 180.0, 300.0, 300.0),
    GeometrySpec("60nm_offset_l",    60.0, -25.0, 195.0, 300.0, 300.0),
    GeometrySpec("65nm_adv_blue",    65.0,   0.0, 140.0, 310.0, 285.0),
    GeometrySpec("65nm_adv_red",     65.0,  40.0, 180.0, 285.0, 310.0),
    GeometrySpec("75nm_headon",      75.0,   0.0, 180.0, 300.0, 300.0),
    GeometrySpec("75nm_cross_r",     75.0,  30.0, 150.0, 300.0, 300.0),
    GeometrySpec("80nm_cross_l",     80.0, -30.0, 210.0, 300.0, 300.0),
    GeometrySpec("90nm_long",        90.0,  10.0, 170.0, 305.0, 295.0),
)

# IOSM-Orta 30 maclik nabiz icin 5 temsili geometri
EXAM_GEOMETRIES_5: tuple[GeometrySpec, ...] = (
    EXAM_GEOMETRIES_10[0],   # 50nm_headon
    EXAM_GEOMETRIES_10[2],   # 60nm_headon
    EXAM_GEOMETRIES_10[4],   # 65nm_adv_blue
    EXAM_GEOMETRIES_10[6],   # 75nm_headon
    EXAM_GEOMETRIES_10[9],   # 90nm_long
)


def build_scenario(spec: GeometrySpec, duration_s: float = DURATION_S, ammo: int = AMMO_COUNT) -> dict:
    sc = copy.deepcopy(load_scenario())
    sc["world"]["duration_s"] = duration_s
    sc["world"]["sleep_s"] = 0.0
    sc["agents"]["blue"]["ammo"] = {"aim120c5": ammo}
    sc["agents"]["red"]["ammo"] = {"aim120c5": ammo}
    sc["agents"]["blue"]["throttle"] = 0.45
    sc["agents"]["red"]["throttle"] = 0.45
    sc["agents"]["blue"]["spawn"].update(
        lat=59.0, long=18.0, alt=ALTITUDE_2D_M, vel=spec.blue_vel_mps, heading=spec.blue_hdg_deg % 360.0
    )
    sc["agents"]["red"]["spawn"].update(
        lat=59.0 + spec.range_nm / 60.0, long=18.0, alt=ALTITUDE_2D_M, vel=spec.red_vel_mps, heading=spec.red_hdg_deg % 360.0
    )
    return sc


def sample_train_geometry(rng: random.Random) -> GeometrySpec:
    r_nm = rng.uniform(50.0, 90.0)
    b_hdg = rng.uniform(-35.0, 35.0)
    r_hdg = 180.0 + rng.uniform(-35.0, 35.0)
    b_vel = rng.uniform(280.0, 315.0)
    r_vel = rng.uniform(280.0, 315.0)
    return GeometrySpec("train", r_nm, b_hdg, r_hdg, b_vel, r_vel)
