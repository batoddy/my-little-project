"""ajan_v5.0 (2D, sabit 10.000 m) icin sabit sinav bataryalari ve egitim bolum ornekleyici.

  - 60 maclik Ana Sinav      : 6 gercek C++ pilotu x 10 sabit baslangic geometrisi (10 km, jitter=0)
  - 30 maclik IOSM-Orta      : 6 IOSM-Orta BC rakibi x 5 sabit baslangic geometrisi (10 km)
  - Egitim ornekleyici       : 10 km sabit, 30-65 NM mesafe, sol/sag capraz ve hafif hiz farklari
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass

from simulator.scenario import load_scenario

ALTITUDE_2D_M = 10000.0
DURATION_S = 600.0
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


@dataclass(frozen=True)
class GeometrySpec:
    tag: str
    range_nm: float
    blue_hdg_deg: float
    red_hdg_deg: float
    blue_vel_mps: float = 300.0
    red_vel_mps: float = 300.0


# 10 sabit baslangic geometrisi: 30 / 40 / 50 / 60 NM, kafa-kafaya + sol/sag capraz + acisal avantaj/dezavantaj + hiz farki
EXAM_GEOMETRIES_10: tuple[GeometrySpec, ...] = (
    GeometrySpec("30nm_headon",      30.0,   0.0, 180.0, 300.0, 300.0),
    GeometrySpec("30nm_offset_r",    30.0,  20.0, 165.0, 300.0, 300.0),
    GeometrySpec("40nm_headon",      40.0,   0.0, 180.0, 300.0, 300.0),
    GeometrySpec("40nm_offset_l",    40.0, -25.0, 195.0, 300.0, 300.0),
    GeometrySpec("40nm_adv_blue",    40.0,   0.0, 140.0, 310.0, 285.0),
    GeometrySpec("40nm_adv_red",     40.0,  40.0, 180.0, 285.0, 310.0),
    GeometrySpec("50nm_headon",      50.0,   0.0, 180.0, 300.0, 300.0),
    GeometrySpec("50nm_cross_r",     50.0,  30.0, 150.0, 300.0, 300.0),
    GeometrySpec("50nm_cross_l",     50.0, -30.0, 210.0, 300.0, 300.0),
    GeometrySpec("60nm_long",        60.0,  10.0, 170.0, 305.0, 295.0),
)

# IOSM-Orta 30 maclik nabiz icin 5 temsili geometri
EXAM_GEOMETRIES_5: tuple[GeometrySpec, ...] = (
    EXAM_GEOMETRIES_10[0],   # 30nm_headon
    EXAM_GEOMETRIES_10[2],   # 40nm_headon
    EXAM_GEOMETRIES_10[4],   # 40nm_adv_blue
    EXAM_GEOMETRIES_10[5],   # 40nm_adv_red
    EXAM_GEOMETRIES_10[6],   # 50nm_headon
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
    r_nm = rng.uniform(30.0, 65.0)
    b_hdg = rng.uniform(-35.0, 35.0)
    r_hdg = 180.0 + rng.uniform(-35.0, 35.0)
    b_vel = rng.uniform(280.0, 315.0)
    r_vel = rng.uniform(280.0, 315.0)
    return GeometrySpec("train", r_nm, b_hdg, r_hdg, b_vel, r_vel)
