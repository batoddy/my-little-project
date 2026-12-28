"""Ajanin gozlemi (tam-1, 129 ham sayi): mavinin Picture'indan uretilen temiz sayi vektoru.

Vektorun duzeni (turns: 9 donus + 3 itki -> 129 ham sayi -> Attention Pooling ile 109 ag girisi):
  5.1 kendim & ortam    15 sayi   irtifa, Mach, g, yatis sin/cos, tirmanma, donus hizi, ileri ivme, gecen sure,
                                  atis bekleme, tetik_acik_mi (0/1), atis_onay_sayaci, yakit_miktari,
                                  savas_irtifasina_gore, kendi_radar_gimbal_payim
  5.2 dusman ucak       14 sayi   gorunur_mu, menzil, ATA sin/cos, irtifa_farki, TA sin/cos, hiz, kapanma,
                                  menzil/Rmax_im, menzil/NEZ_im, dusman_donus_hizi, dusman_dikey_hizi,
                                  son_dusman_atisindan_sure
  5.3 dusman fuzeleri   4 x 13    siralanmamis 4 yuva -> Attention Pooling (32); bos yuvalar var_mi=0 maskeli:
                        = 52 sayi var_mi, menzil, ATA sin/cos, irtifa_farki, Mach, kapanma,
                                  goreli_hiz_yonu (sin, cos), los_rate, atistan_gecen_sure, fuze_ivmesi, pitbull_mu
  5.4 fuze sayilari      4 sayi   rafimda_hazir, dusmanin_attigi, havada_dusman_fuzesi, havada_kendi_fuzem (/ 6)
  5.5 kendi fuzelerim   4 x 8     siralanmamis 4 yuva -> Attention Pooling (32); bos yuvalar var_mi=0 maskeli:
                        = 32 sayi var_mi, Mach, gudumlu_mu, pitbull_mu, hedefe_menzil, hedefe_kapanma,
                                  hedefe_kalan_sure, pitbulla_kalan_sure
  5.6 gecmis            12 sayi   son_manevra one-hot (9) + son_itki one-hot (3)
  Toplam: 15 + 14 + 52 + 4 + 32 + 12 = 129 ham sayi.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bvr_pilots import engagement, geometry

OBSERVATION_VERSION = "tam-1"

ALTITUDE_SCALE_FT = 40000.0
ALTITUDE_DIFFERENCE_SCALE_FT = 10000.0
MACH_SCALE = 2.0
MISSILE_MACH_SCALE = 4.0
RANGE_SCALE_NM = 100.0
AIRCRAFT_SPEED_SCALE_KT = 1000.0
TURN_RATE_SCALE_DPS = 20.0
CLOSURE_SCALE_KT = 2500.0
LOS_RATE_SCALE_DPS = 10.0
LOS_RATE_CLIP = 3.0
MISSILE_ACCEL_SCALE_G = 20.0
MISSILE_ACCEL_CLIP = 2.0
KT_S_TO_G = 0.5144444444444445 / 9.80665
TIME_SCALE_S = 60.0
TIME_CAP_S = 120.0
MISSILE_COUNT_SCALE = 6.0
DLZ_RATIO_CAP = 5.0

OWN_SIZE = 15
CAN_FIRE_INDEX = 10                                  # tetik_acik_mi (0/1): MaskedActorCriticPolicy maskesi
ENEMY_AIRCRAFT_SIZE = 14
ENEMY_SEEN_INDEX = OWN_SIZE                          # 15
ENEMY_ATA_SINE_INDEX = OWN_SIZE + 2                  # 17
ENEMY_ATA_COSINE_INDEX = OWN_SIZE + 3                # 18
RANGE_TO_MY_MAX_INDEX = OWN_SIZE + 9                 # 24
RANGE_TO_MY_NEZ_INDEX = OWN_SIZE + 10                # 25

ENEMY_MISSILE_SLOTS = 4
ENEMY_MISSILE_SIZE = 13
ENEMY_MISSILE_START = OWN_SIZE + ENEMY_AIRCRAFT_SIZE                                   # 29
ENEMY_MISSILE_END = ENEMY_MISSILE_START + ENEMY_MISSILE_SLOTS * ENEMY_MISSILE_SIZE     # 81
THREAT1_EXISTS_INDEX = ENEMY_MISSILE_START                                             # 29

MISSILE_COUNT_SIZE = 4
MISSILE_COUNT_START = ENEMY_MISSILE_END                                                # 81
MISSILE_COUNT_END = MISSILE_COUNT_START + MISSILE_COUNT_SIZE                           # 85
ENEMY_FIRED_INDEX = MISSILE_COUNT_START + 1                                            # 82

OWN_MISSILE_SLOTS = 4
OWN_MISSILE_SIZE = 8
OWN_MISSILE_START = MISSILE_COUNT_END                                                  # 85
OWN_MISSILE_END = OWN_MISSILE_START + OWN_MISSILE_SLOTS * OWN_MISSILE_SIZE             # 117

PAST_ACTION_START = OWN_MISSILE_END                                                    # 117

GUIDED_MODES = ("datalink", "seeker")
FIRED_STATES = ("in_flight", "ended")


@dataclass
class ObservationState:
    """Bolum boyunca dusman donus hizi ve son dusman atis zamanini tutan hafif bellek."""
    prev_enemy_heading_deg: float | None = None
    prev_time_s: float | None = None
    enemy_turn_rate_dps: float = 0.0
    last_enemy_launch_time_s: float | None = None
    seen_enemy_missile_ids: set[str] | None = None

    def reset(self):
        self.prev_enemy_heading_deg = None
        self.prev_time_s = None
        self.enemy_turn_rate_dps = 0.0
        self.last_enemy_launch_time_s = None
        self.seen_enemy_missile_ids = set()

    def update(self, picture) -> None:
        if self.seen_enemy_missile_ids is None:
            self.seen_enemy_missile_ids = set()

        now_s = picture.time_s
        if picture.has_enemy and now_s is not None:
            hdg = float(picture.enemy.heading_deg)
            if self.prev_enemy_heading_deg is not None and self.prev_time_s is not None and now_s > self.prev_time_s:
                delta_deg = ((hdg - self.prev_enemy_heading_deg + 180.0) % 360.0) - 180.0
                self.enemy_turn_rate_dps = delta_deg / (now_s - self.prev_time_s)
            self.prev_enemy_heading_deg = hdg
            self.prev_time_s = now_s
        elif not picture.has_enemy:
            self.enemy_turn_rate_dps = 0.0

        # Yeni gorulen dusman fuzesinden son atis zamanini yakala
        for missile in picture.enemy_missiles:
            mid = missile.missile_id
            if mid is not None and missile.state in FIRED_STATES and mid not in self.seen_enemy_missile_ids:
                self.seen_enemy_missile_ids.add(mid)
                if now_s is not None:
                    launch_t = max(0.0, now_s - float(missile.flight_time_s))
                    if self.last_enemy_launch_time_s is None or launch_t > self.last_enemy_launch_time_s:
                        self.last_enemy_launch_time_s = launch_t

    def time_since_enemy_launch_s(self, picture) -> float:
        now_s = picture.time_s
        if now_s is None or self.last_enemy_launch_time_s is None:
            return TIME_CAP_S
        return max(0.0, min(now_s - self.last_enemy_launch_time_s, TIME_CAP_S))


def observation_size(action_count: int = 9, throttle_count: int = 3) -> int:
    return (
        OWN_SIZE
        + ENEMY_AIRCRAFT_SIZE
        + ENEMY_MISSILE_SLOTS * ENEMY_MISSILE_SIZE
        + MISSILE_COUNT_SIZE
        + OWN_MISSILE_SLOTS * OWN_MISSILE_SIZE
        + action_count
        + throttle_count
    )


def observation_feature_names(action_names, throttle_names=()):
    own = [
        "irtifa", "Mach", "g_yuku", "yatis sin", "yatis cos", "tirmanma",
        "donus_hizi", "ileri_ivme", "gecen_sure", "atis_bekleme", "tetik_acik_mi",
        "atis_onay_sayaci", "yakit_miktari", "savas_irtifasina_gore", "kendi_radar_gimbal_payim",
    ]
    enemy = [
        "gorunur_mu", "menzil", "ATA sin", "ATA cos", "irtifa_farki",
        "TA sin", "TA cos", "hiz", "kapanma", "menzil / Rmax_im", "menzil / NEZ_im",
        "dusman_donus_hizi", "dusman_dikey_hizi", "son_dusman_atisindan_sure",
    ]
    enemy_missile = [
        "var_mi", "menzil", "ATA sin", "ATA cos", "irtifa_farki", "Mach", "kapanma",
        "goreli_hiz_yonu sin", "goreli_hiz_yonu cos", "los_rate",
        "atistan_gecen_sure", "fuze_ivmesi", "pitbull_mu",
    ]
    counts = ["rafimda_hazir", "dusmanin_attigi", "havada_dusman_fuzesi", "havada_kendi_fuzem"]
    own_missile = [
        "var_mi", "Mach", "gudumlu_mu", "pitbull_mu",
        "hedefe_menzil", "hedefe_kapanma", "hedefe_kalan_sure", "pitbulla_kalan_sure",
    ]
    named = (
        [("kendim", f"ben: {n}") for n in own]
        + [("dusman ucak", f"dusman: {n}") for n in enemy]
        + [("dusman fuzeleri", f"tehdit {s + 1} {n}") for s in range(ENEMY_MISSILE_SLOTS) for n in enemy_missile]
        + [("fuze sayilari", f"sayi: {n}") for n in counts]
        + [("kendi fuzelerim", f"fuzem {s + 1} {n}") for s in range(OWN_MISSILE_SLOTS) for n in own_missile]
        + [("son eylem", f"son: {n}") for n in action_names]
        + [("son itki", f"son itki: {n}") for n in throttle_names]
    )
    expected = observation_size(len(action_names), len(throttle_names))
    if len(named) != expected:
        raise ValueError(f"Gozlem adlari ({len(named)}) gozlem boyuyla ({expected}) uyusmuyor.")
    return named


def build_observation(
    picture,
    last_action,
    action_count,
    time_fraction,
    cooldown_fraction=0.0,
    can_fire_now=False,
    fire_confirm_fraction=0.0,
    last_throttle=None,
    throttle_count=0,
    obs_state: ObservationState | None = None,
):
    if obs_state is not None:
        obs_state.update(picture)
    values = (
        own_features(picture, time_fraction, cooldown_fraction, can_fire_now, fire_confirm_fraction)
        + enemy_aircraft_features(picture, obs_state)
        + enemy_missile_features(picture)
        + missile_count_features(picture)
        + own_missile_features(picture)
        + last_action_features(last_action, action_count)
        + last_action_features(last_throttle, throttle_count)
    )
    return np.array(values, dtype=np.float32)


def own_features(picture, time_fraction, cooldown_fraction, can_fire_now, fire_confirm_fraction):
    own = picture.own
    roll_rad = math.radians(own.roll_deg)
    combat_altitude_ft = own.altitude_ft if (picture.combat_altitude_ft is None) else picture.combat_altitude_ft
    own_gimbal_deg = max(float(picture.profile.radar_gimbal_deg), 1e-3)
    own_radar_margin = (
        (own_gimbal_deg - abs(picture.ata_deg)) / own_gimbal_deg if picture.has_enemy else 0.0
    )
    return [
        own.altitude_ft / ALTITUDE_SCALE_FT,
        own.mach / MACH_SCALE,
        picture.load_factor_g / picture.profile.max_g,
        math.sin(roll_rad),
        math.cos(roll_rad),
        climb_sine(own),
        picture.turn_rate_dps / TURN_RATE_SCALE_DPS,
        picture.longitudinal_accel_g,
        float(time_fraction),
        float(cooldown_fraction),
        float(can_fire_now),
        float(fire_confirm_fraction),
        picture.fuel_fraction,
        (own.altitude_ft - combat_altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT,
        own_radar_margin,
    ]


def enemy_aircraft_features(picture, obs_state: ObservationState | None = None):
    if not picture.has_enemy:
        return [0.0] * ENEMY_AIRCRAFT_SIZE
    ata_rad = math.radians(picture.ata_deg)
    ta_rad = math.radians(picture.ta_deg)
    rmax_nm = max(engagement.wez_max_nm(picture.own, picture.enemy), 1e-3)
    my_nez_nm = max(engagement.nez_nm(picture.enemy, picture.own), 1e-3)
    rng = picture.range_3d_nm
    enemy_turn_dps = obs_state.enemy_turn_rate_dps if obs_state is not None else 0.0
    since_launch_s = obs_state.time_since_enemy_launch_s(picture) if obs_state is not None else TIME_CAP_S
    return [
        1.0,
        rng / RANGE_SCALE_NM,
        math.sin(ata_rad),
        math.cos(ata_rad),
        (picture.enemy.altitude_ft - picture.own.altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT,
        math.sin(ta_rad),
        math.cos(ta_rad),
        geometry.speed_kt(picture.enemy) / AIRCRAFT_SPEED_SCALE_KT,
        picture.closure_kt / CLOSURE_SCALE_KT,
        min(rng / rmax_nm, DLZ_RATIO_CAP),
        min(rng / my_nez_nm, DLZ_RATIO_CAP),
        enemy_turn_dps / TURN_RATE_SCALE_DPS,
        climb_sine(picture.enemy),
        min(since_launch_s, TIME_CAP_S) / TIME_SCALE_S,
    ]


def enemy_missile_features(picture):
    """4 yuva x 13 = 52 sayi, SIRALAMASIZ (dogal slot sirasi -> Attention Pooling)."""
    in_flight = [
        m for m in picture.enemy_missiles
        if (m.state == "in_flight" and m.kinematics is not None)
    ]
    features = []
    own = picture.own
    for slot in range(ENEMY_MISSILE_SLOTS):
        if slot < len(in_flight):
            missile = in_flight[slot]
            k = missile.kinematics
            ata_rad = math.radians(geometry.ata_deg(own, k))
            rel_hdg_rad = math.radians(k.heading_deg - own.heading_deg)
            los_rate_dps = geometry.los_rate_deg_s(own, k)
            los_norm = max(-LOS_RATE_CLIP, min(los_rate_dps / LOS_RATE_SCALE_DPS, LOS_RATE_CLIP))
            accel_g = float(missile.acceleration_kt_s) * KT_S_TO_G
            accel_norm = max(-MISSILE_ACCEL_CLIP, min(accel_g / MISSILE_ACCEL_SCALE_G, MISSILE_ACCEL_CLIP))
            features += [
                1.0,
                geometry.range_3d_nm(own, k) / RANGE_SCALE_NM,
                math.sin(ata_rad),
                math.cos(ata_rad),
                (k.altitude_ft - own.altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT,
                k.mach / MISSILE_MACH_SCALE,
                geometry.closure_kt(own, k) / CLOSURE_SCALE_KT,
                math.sin(rel_hdg_rad),
                math.cos(rel_hdg_rad),
                los_norm,
                min(float(missile.flight_time_s), TIME_CAP_S) / TIME_SCALE_S,
                accel_norm,
                float(missile.is_active),
            ]
        else:
            features += [0.0] * ENEMY_MISSILE_SIZE
    return features


def missile_count_features(picture):
    own_ready = sum(1 for m in picture.own_missiles if m.state == "ready")
    enemy_launched = sum(1 for m in picture.enemy_missiles if m.state in FIRED_STATES)
    enemy_in_flight = sum(1 for m in picture.enemy_missiles if m.state == "in_flight")
    own_in_flight = sum(1 for m in picture.own_missiles if m.state == "in_flight")
    return [count / MISSILE_COUNT_SCALE for count in (own_ready, enemy_launched, enemy_in_flight, own_in_flight)]


def own_missile_features(picture):
    """4 yuva x 8 = 32 sayi, SIRALAMASIZ (dogal slot sirasi -> Attention Pooling)."""
    in_flight = [
        m for m in picture.own_missiles
        if (m.state == "in_flight" and m.kinematics is not None)
    ]
    features = []
    for slot in range(OWN_MISSILE_SLOTS):
        if slot < len(in_flight):
            missile = in_flight[slot]
            k = missile.kinematics
            is_guided = (missile.guidance_mode in GUIDED_MODES)
            if picture.has_enemy:
                rng_nm = geometry.range_3d_nm(picture.enemy, k)
                closure = geometry.closure_kt(picture.enemy, k)
                tti_s = time_to_go_s(picture.enemy, k)
                if missile.is_pitbull:
                    pitbull_s = 0.0
                else:
                    gap_nm = max(rng_nm - engagement.AIM120C_PITBULL_RANGE_NM, 0.0)
                    pitbull_s = min(gap_nm / (closure / 3600.0), TIME_CAP_S) if closure > 1.0 else TIME_CAP_S
                features += [
                    1.0,
                    k.mach / MISSILE_MACH_SCALE,
                    float(is_guided),
                    float(missile.is_pitbull),
                    rng_nm / RANGE_SCALE_NM,
                    closure / CLOSURE_SCALE_KT,
                    tti_s / TIME_SCALE_S,
                    pitbull_s / TIME_SCALE_S,
                ]
            else:
                features += [1.0, k.mach / MISSILE_MACH_SCALE, float(is_guided), float(missile.is_pitbull), 0.0, 0.0, 0.0, 0.0]
        else:
            features += [0.0] * OWN_MISSILE_SIZE
    return features


def last_action_features(last_action, action_count):
    features = [0.0] * action_count
    if last_action is not None and 0 <= last_action < action_count:
        features[last_action] = 1.0
    return features


def climb_sine(kinematics):
    speed = geometry.speed_kt(kinematics)
    return 0.0 if (speed <= 1e-9) else (-kinematics.velocity_ned_kt[2] / speed)


def time_to_go_s(target, missile_kinematics):
    return min(geometry.time_to_impact_s(target, missile_kinematics), TIME_CAP_S)
