"""Ajan v6 gercekci sensor gozlemi (tam-2-sensor, 100 ham float) ve Asimetrik Kritik gercek durumu (state_truth, 134 ham float).

tam-2-sensor duzeni (100 ham float -> Attention Pooling ile 96 -> GRU(128)):
  5.1 kendim & ortam      15 sayi   [ 0..14]  v5 ile birebir ayni (indeks 10 = tetik_acik_mi)
  5.2 dusman ucak         18 sayi   [15..32]  radar_tracked, has_track_memory, track_age_norm,
                                              est_menzil, est_ATA(sin,cos), est_irtifa_farki, est_TA(sin,cos),
                                              est_hiz, est_kapanma, est_menzil/Rmax, est_menzil/NEZ,
                                              est_dusman_donus_hizi, est_dusman_dikey_hizi,
                                              rwr_dusman_aktif, rwr_dusman_ata(sin,cos)
  5.3 gelen fuze uyarisi  4x5 = 20  [33..52]  sirasiz -> Attention Pool (16); bos yuvalar var_mi=0 maskeli:
                                              var_mi, uyari_ata_sin, uyari_ata_cos, uyari_suresi, pitbull_rwr_mi
  5.4 fuze sayilari        3 sayi   [53..55]  rafimda_hazir, havada_kendi_fuzem, aktif_uyari_sayisi (/ 6)
  5.5 kendi fuzelerim     4x8 = 32  [56..87]  sirasiz -> Attention Pool (32); hedef mesafesi YALNIZ enemy_estimated'dan!
  5.6 gecmis              12 sayi   [88..99]  son_manevra one-hot (9) + son_itki one-hot (3)
  Toplam: 15 + 18 + 20 + 3 + 32 + 12 = 100 ham float.

state_truth duzeni (134 ham float, YALNIZ egitimde Asimetrik Kritik'e gider):
  [  0..128]  tam-1 (129 float, gercek dusman + tum gercek dusman fuzeleri)
  [129..133]  5 sensor durum bayragi (radar_tracked, has_track_memory, track_age_norm, rwr_dusman_aktif, aktif_uyari_sayisi/6)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bvr_pilots import engagement, geometry
from otopilot_agent.env.observation import (
    AIRCRAFT_SPEED_SCALE_KT,
    ALTITUDE_DIFFERENCE_SCALE_FT,
    CAN_FIRE_INDEX,
    CLOSURE_SCALE_KT,
    DLZ_RATIO_CAP,
    MISSILE_COUNT_SCALE,
    MISSILE_MACH_SCALE,
    OWN_MISSILE_SIZE,
    OWN_MISSILE_SLOTS,
    OWN_SIZE,
    RANGE_SCALE_NM,
    TIME_CAP_S,
    TIME_SCALE_S,
    TURN_RATE_SCALE_DPS,
    GUIDED_MODES,
    ObservationState,
    build_observation,
    climb_sine,
    last_action_features,
    observation_size,
    own_features,
    time_to_go_s,
)

SENSOR_OBSERVATION_VERSION = "tam-2-sensor"
TRACK_AGE_SCALE_S = 30.0
WARNING_AGE_SCALE_S = 30.0

SENSOR_ENEMY_AIRCRAFT_SIZE = 18
SENSOR_WARNING_SLOTS = 4
SENSOR_WARNING_SIZE = 5
SENSOR_WARNING_START = OWN_SIZE + SENSOR_ENEMY_AIRCRAFT_SIZE                                   # 33
SENSOR_WARNING_END = SENSOR_WARNING_START + SENSOR_WARNING_SLOTS * SENSOR_WARNING_SIZE         # 53

SENSOR_COUNT_SIZE = 3
SENSOR_COUNT_START = SENSOR_WARNING_END                                                        # 53
SENSOR_COUNT_END = SENSOR_COUNT_START + SENSOR_COUNT_SIZE                                      # 56

SENSOR_OWN_MISSILE_START = SENSOR_COUNT_END                                                    # 56
SENSOR_OWN_MISSILE_END = SENSOR_OWN_MISSILE_START + OWN_MISSILE_SLOTS * OWN_MISSILE_SIZE       # 88
SENSOR_PAST_ACTION_START = SENSOR_OWN_MISSILE_END                                              # 88

TRUTH_SENSOR_FLAG_COUNT = 5


def _wrap_180(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def sensor_observation_size(action_count: int = 9, throttle_count: int = 3) -> int:
    return (
        OWN_SIZE
        + SENSOR_ENEMY_AIRCRAFT_SIZE
        + SENSOR_WARNING_SLOTS * SENSOR_WARNING_SIZE
        + SENSOR_COUNT_SIZE
        + OWN_MISSILE_SLOTS * OWN_MISSILE_SIZE
        + action_count
        + throttle_count
    )


def truth_state_size(action_count: int = 9, throttle_count: int = 3) -> int:
    return observation_size(action_count, throttle_count) + TRUTH_SENSOR_FLAG_COUNT


@dataclass
class SensorObservationState:
    """Sadece canli radar olcumlerinden dusman donus hizi (deg/s) hesaplar (kayipla 0)."""
    prev_enemy_heading_deg: float | None = None
    prev_time_s: float | None = None
    enemy_turn_rate_dps: float = 0.0

    def reset(self):
        self.prev_enemy_heading_deg = None
        self.prev_time_s = None
        self.enemy_turn_rate_dps = 0.0

    def update(self, picture) -> None:
        now_s = picture.time_s
        if picture.enemy_tracked and picture.enemy is not None and now_s is not None:
            hdg = float(picture.enemy.heading_deg)
            if self.prev_enemy_heading_deg is not None and self.prev_time_s is not None and now_s > self.prev_time_s:
                delta_deg = _wrap_180(hdg - self.prev_enemy_heading_deg)
                self.enemy_turn_rate_dps = delta_deg / (now_s - self.prev_time_s)
            self.prev_enemy_heading_deg = hdg
            self.prev_time_s = now_s
        else:
            self.prev_enemy_heading_deg = None
            self.prev_time_s = None
            self.enemy_turn_rate_dps = 0.0


def sensor_observation_feature_names(action_names, throttle_names=()):
    own = [
        "irtifa", "Mach", "g_yuku", "yatis sin", "yatis cos", "tirmanma",
        "donus_hizi", "ileri_ivme", "gecen_sure", "atis_bekleme", "tetik_acik_mi",
        "atis_onay_sayaci", "yakit_miktari", "savas_irtifasina_gore", "kendi_radar_gimbal_payim",
    ]
    enemy = [
        "radar_tracked", "has_track_memory", "track_age_norm",
        "est_menzil", "est_ATA sin", "est_ATA cos", "est_irtifa_farki",
        "est_TA sin", "est_TA cos", "est_hiz", "est_kapanma",
        "est_menzil / Rmax_im", "est_menzil / NEZ_im",
        "est_dusman_donus_hizi", "est_dusman_dikey_hizi",
        "rwr_dusman_aktif", "rwr_dusman_ata sin", "rwr_dusman_ata cos",
    ]
    warn = ["var_mi", "uyari_ata sin", "uyari_ata cos", "uyari_suresi", "pitbull_rwr_mi"]
    counts = ["rafimda_hazir", "havada_kendi_fuzem", "aktif_uyari_sayisi"]
    own_m = [
        "var_mi", "Mach", "gudumlu_mu", "pitbull_mu",
        "est_hedefe_menzil", "est_hedefe_kapanma", "est_hedefe_kalan_sure", "est_pitbulla_kalan_sure",
    ]
    named = (
        [("kendim", f"ben: {n}") for n in own]
        + [("dusman ucak", f"dusman: {n}") for n in enemy]
        + [("fuze uyarilari", f"uyari {s + 1} {n}") for s in range(SENSOR_WARNING_SLOTS) for n in warn]
        + [("fuze sayilari", f"sayi: {n}") for n in counts]
        + [("kendi fuzelerim", f"fuzem {s + 1} {n}") for s in range(OWN_MISSILE_SLOTS) for n in own_m]
        + [("son eylem", f"son: {n}") for n in action_names]
        + [("son itki", f"son itki: {n}") for n in throttle_names]
    )
    expected = sensor_observation_size(len(action_names), len(throttle_names))
    if len(named) != expected:
        raise ValueError(f"Sensor gozlem adlari ({len(named)}) boyutuyla ({expected}) uyusmuyor.")
    return named


def _sensor_enemy_features(picture, obs_state: SensorObservationState | None) -> list[float]:
    rwr_active = 1.0 if picture.rwr_enemy_active else 0.0
    if picture.rwr_enemy_active and picture.rwr_enemy_bearing_deg is not None:
        rwr_rel = math.radians(_wrap_180(picture.rwr_enemy_bearing_deg - picture.own.heading_deg))
        rwr_sin, rwr_cos = math.sin(rwr_rel), math.cos(rwr_rel)
    else:
        rwr_sin, rwr_cos = 0.0, 0.0

    est = picture.enemy_estimated
    if est is None:
        return [0.0, 0.0, 1.0] + [0.0] * 12 + [rwr_active, rwr_sin, rwr_cos]

    ata_rad = math.radians(picture.ata_deg)
    ta_rad = math.radians(picture.ta_deg)
    rmax_nm = max(engagement.wez_max_nm(picture.own, est), 1e-3)
    my_nez_nm = max(engagement.nez_nm(est, picture.own), 1e-3)
    rng = picture.range_3d_nm
    age_norm = min(max(0.0, float(picture.enemy_track_age_s)) / TRACK_AGE_SCALE_S, 1.0)
    turn_dps = obs_state.enemy_turn_rate_dps if (obs_state is not None and picture.enemy_tracked) else 0.0
    return [
        1.0 if picture.enemy_tracked else 0.0,
        1.0,
        age_norm,
        rng / RANGE_SCALE_NM,
        math.sin(ata_rad),
        math.cos(ata_rad),
        (est.altitude_ft - picture.own.altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT,
        math.sin(ta_rad),
        math.cos(ta_rad),
        geometry.speed_kt(est) / AIRCRAFT_SPEED_SCALE_KT,
        picture.closure_kt / CLOSURE_SCALE_KT,
        min(rng / rmax_nm, DLZ_RATIO_CAP),
        min(rng / my_nez_nm, DLZ_RATIO_CAP),
        turn_dps / TURN_RATE_SCALE_DPS,
        climb_sine(est),
        rwr_active,
        rwr_sin,
        rwr_cos,
    ]


def _sensor_warning_features(picture) -> tuple[list[float], int]:
    active = [m for m in picture.enemy_missiles if m.state == "in_flight" and m.bearing_deg is not None]
    features: list[float] = []
    own_hdg = float(picture.own.heading_deg)
    for slot in range(SENSOR_WARNING_SLOTS):
        if slot < len(active):
            m = active[slot]
            rel_rad = math.radians(_wrap_180(float(m.bearing_deg) - own_hdg))
            age_norm = min(max(0.0, float(m.warning_age_s)) / WARNING_AGE_SCALE_S, 1.0)
            is_pitbull_rwr = 1.0 if (m.is_active or m.source == "rwr_active") else 0.0
            features += [1.0, math.sin(rel_rad), math.cos(rel_rad), age_norm, is_pitbull_rwr]
        else:
            features += [0.0] * SENSOR_WARNING_SIZE
    return features, len(active)


def _sensor_own_missile_features(picture) -> list[float]:
    in_flight = [m for m in picture.own_missiles if m.state == "in_flight" and m.kinematics is not None]
    est = picture.enemy_estimated
    features: list[float] = []
    for slot in range(OWN_MISSILE_SLOTS):
        if slot < len(in_flight):
            m = in_flight[slot]
            k = m.kinematics
            is_guided = m.guidance_mode in GUIDED_MODES
            if est is not None:
                rng_nm = geometry.range_3d_nm(est, k)
                closure = geometry.closure_kt(est, k)
                tti_s = time_to_go_s(est, k)
                if m.is_pitbull:
                    pitbull_s = 0.0
                else:
                    gap_nm = max(rng_nm - engagement.AIM120C_PITBULL_RANGE_NM, 0.0)
                    pitbull_s = min(gap_nm / (closure / 3600.0), TIME_CAP_S) if closure > 1.0 else TIME_CAP_S
                features += [
                    1.0,
                    k.mach / MISSILE_MACH_SCALE,
                    float(is_guided),
                    float(m.is_pitbull),
                    rng_nm / RANGE_SCALE_NM,
                    closure / CLOSURE_SCALE_KT,
                    tti_s / TIME_SCALE_S,
                    pitbull_s / TIME_SCALE_S,
                ]
            else:
                features += [1.0, k.mach / MISSILE_MACH_SCALE, float(is_guided), float(m.is_pitbull), 0.0, 0.0, 0.0, 0.0]
        else:
            features += [0.0] * OWN_MISSILE_SIZE
    return features


def build_sensor_observation(
    picture,
    last_action,
    action_count,
    time_fraction,
    cooldown_fraction=0.0,
    can_fire_now=False,
    fire_confirm_fraction=0.0,
    last_throttle=None,
    throttle_count=0,
    obs_state: SensorObservationState | None = None,
) -> np.ndarray:
    """tam-2-sensor (100 ham float): sifir ground-truth sizintili gercekci aktor gozlemi."""
    if obs_state is not None:
        obs_state.update(picture)
    warn_feats, active_warn_count = _sensor_warning_features(picture)
    own_ready = sum(1 for m in picture.own_missiles if m.state == "ready")
    own_in_flight = sum(1 for m in picture.own_missiles if m.state == "in_flight")
    counts = [c / MISSILE_COUNT_SCALE for c in (own_ready, own_in_flight, active_warn_count)]
    values = (
        own_features(picture, time_fraction, cooldown_fraction, can_fire_now, fire_confirm_fraction)
        + _sensor_enemy_features(picture, obs_state)
        + warn_feats
        + counts
        + _sensor_own_missile_features(picture)
        + last_action_features(last_action, action_count)
        + last_action_features(last_throttle, throttle_count)
    )
    return np.array(values, dtype=np.float32)


def build_truth_packet(blue_packet: dict, red_packet: dict) -> dict:
    """Egitim icinde Asimetrik Kritik icin blue + red paketlerinden tam harita paketi kurar (bvr-sim'de hile yok!)."""
    red_own = red_packet["own"]
    contacts = [
        dict(
            id=red_own["id"],
            team=red_own["team"],
            tracked=bool(red_own["health"] > 0),
            source="truth",
            age_s=0.0,
            kinematics=red_own["kinematics"],
        )
    ]
    warnings = [
        dict(
            missile_id=w["id"],
            owner_id=red_own["id"],
            designation=w["designation"],
            source="truth",
            flight_time_s=w["flight_time_s"] or 0.0,
            is_active=(w["guidance_mode"] == "seeker"),
            kinematics=w["kinematics"],
        )
        for w in red_packet["weapons"]
        if w["state"] == "in_flight" and w.get("kinematics") is not None
    ]
    return dict(
        own=blue_packet["own"],
        rwr=[],
        weapons=blue_packet["weapons"],
        contacts=contacts,
        warnings=warnings,
        events=blue_packet["events"],
    )


def build_truth_state(
    truth_picture,
    sensor_obs: np.ndarray,
    last_action,
    action_count,
    time_fraction,
    cooldown_fraction=0.0,
    can_fire_now=False,
    fire_confirm_fraction=0.0,
    last_throttle=None,
    throttle_count=0,
    truth_obs_state: ObservationState | None = None,
) -> np.ndarray:
    """Asimetrik Kritik icin 134 float = tam-1 (129) + 5 aktor sensor durum bayragi."""
    base = build_observation(
        truth_picture,
        last_action=last_action,
        action_count=action_count,
        time_fraction=time_fraction,
        cooldown_fraction=cooldown_fraction,
        can_fire_now=can_fire_now,
        fire_confirm_fraction=fire_confirm_fraction,
        last_throttle=last_throttle,
        throttle_count=throttle_count,
        obs_state=truth_obs_state,
    )
    # sensor_obs icinden 5 gorunurluk bayragi: [15] tracked, [16] has_mem, [17] age_norm, [30] rwr_active, [55] active_warn/6
    flags = np.array(
        [sensor_obs[15], sensor_obs[16], sensor_obs[17], sensor_obs[30], sensor_obs[55]],
        dtype=np.float32,
    )
    return np.concatenate([base, flags], axis=0)
