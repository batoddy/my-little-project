"""Ajanın gözlemi (bvr-gozlem-3, 80 sayı): mavinin Picture'ından üretilen temiz sayı vektörü. Ağın gördüğü tek şey budur.

Vektörün düzeni (turns: 9 dönüş + 3 itki → 80 sayı):
  kendim            14 sayı   irtifa, Mach, g, yatış sin/cos, tırmanma, dönüş hızı, ileri ivme, geçen süre,
                              atış bekleme, tetik açık (0/1), atış onay sayacı (0..1), yakıt oranı,
                              savaş irtifasına göre irtifa
  düşman uçak       14 sayı   görünür mü (0/1), menzil, ATA sin/cos, irtifa farkı, TA sin/cos, hız, kapanma,
                              radar payı, menzil / Rmax'ım, menzil / NEZ'im, menzil / düşmanın NEZ'i, menzil / MAR'ım
  düşman füzeleri   10 sayı × 2 yuva   en tehlikeli 2 füze (TTI sırasıyla): var mı, menzil, ATA sin/cos, irtifa farkı,
                                       Mach, kapanma, kalan süre, pitbull, yenildi
  füze sayıları      4 sayı   rafımdaki hazır, düşmanın attığı, havadaki düşman füzesi, havadaki kendi füzem (/ 6)
  kendi füzelerim    8 sayı × 2 yuva   hedefe kalan süre sırasıyla: var mı, Mach, güdümlü, pitbull, yenildi,
                                       hedefe menzil, hedefe kalan süre, pitbulla kalan menzil payı
  son eylem         dönüş one-hot (9) + itki one-hot (3)
  Toplam: 14 + 14 + 20 + 4 + 16 + 9 + 3 = 80 sayı.

Yuvalar atış sırasına değil tehlikeye göre dolar: ağ aynı şeyi her yuva için ayrı öğrenmez, bitmiş füzeler yuva tutmaz.
Açılar sin/cos olarak verilir: 179° ile −179° birbirine yakın görünür, ±180 sıçraması olmaz."""
import math

import numpy as np

from bvr_pilots import engagement, geometry

OBSERVATION_VERSION = "bvr-gozlem-3"

ALTITUDE_SCALE_FT = 40000.0
ALTITUDE_DIFFERENCE_SCALE_FT = 10000.0
MACH_SCALE = 2.0
MISSILE_MACH_SCALE = 4.0
RANGE_SCALE_NM = 100.0
AIRCRAFT_SPEED_SCALE_KT = 1000.0
TURN_RATE_SCALE_DPS = 20.0
CLOSURE_SCALE_KT = 2500.0
TIME_TO_GO_SCALE_S = 60.0
TIME_TO_GO_CAP_S = 120.0                 # füze yaklaşmıyorsa (kapanma ≤ 0) çarpmaya kalan süre bu değerde tutulur
MISSILE_COUNT_SCALE = 6.0                # füze sayıları bu sayıya bölünür (en çok 6 füze)
DLZ_RATIO_CAP = 5.0                      # menzil / Rmax, NEZ, MAR oranlarının tavanı
PITBULL_MARGIN_SCALE_NM = 30.0           # kendi füzesinin pitbulla kalan menzil ölçeği

OWN_SIZE = 14
CAN_FIRE_INDEX = 10                                  # "tetik açık mı" (0/1): MaskedActorCriticPolicy maskesi
ENEMY_AIRCRAFT_SIZE = 14
ENEMY_SEEN_INDEX = OWN_SIZE                          # 14: düşman görünür mü
ENEMY_ATA_SINE_INDEX = OWN_SIZE + 2                  # 16: düşmanın burnuma açısı (ATA) sin/cos
ENEMY_ATA_COSINE_INDEX = OWN_SIZE + 3                # 17
RANGE_TO_MY_MAX_INDEX = OWN_SIZE + 10                # 24: menzil / Rmax'ım
RANGE_TO_MY_NEZ_INDEX = OWN_SIZE + 11                # 25: menzil / NEZ'im
ENEMY_MISSILE_SLOTS = 2
MISSILE_SIZE = 10
THREAT1_EXISTS_INDEX = OWN_SIZE + ENEMY_AIRCRAFT_SIZE   # 28: en tehlikeli düşman füzesi var mı
MISSILE_COUNT_SIZE = 4
ENEMY_FIRED_INDEX = THREAT1_EXISTS_INDEX + MISSILE_SIZE * ENEMY_MISSILE_SLOTS + 1   # 49: düşmanın attığı / 6
OWN_MISSILE_SLOTS = 2
OWN_MISSILE_SIZE = 8
GUIDED_MODES = ("datalink", "seeker")
FIRED_STATES = ("in_flight", "ended")


def observation_size(action_count, throttle_count=0):
    return (OWN_SIZE + ENEMY_AIRCRAFT_SIZE + MISSILE_SIZE * ENEMY_MISSILE_SLOTS + MISSILE_COUNT_SIZE
            + OWN_MISSILE_SIZE * OWN_MISSILE_SLOTS + action_count + throttle_count)


# Gözlemdeki her sayının adı ve grubu, sırasıyla (açıklanabilirlik ve görüntüleyici için).
def observation_feature_names(action_names, throttle_names=()):
    own = ["irtifa", "Mach", "g", "yatış sin", "yatış cos", "tırmanma", "dönüş hızı", "ileri ivme",
           "geçen süre", "atış bekleme", "tetik açık", "atış onay sayacı", "yakıt oranı", "savaş irtifasına göre"]
    enemy = ["görünür mü", "menzil", "ATA sin", "ATA cos", "irtifa farkı", "TA sin", "TA cos", "hız", "kapanma",
             "radar payı", "menzil / Rmax'ım", "menzil / NEZ'im", "menzil / düşmanın NEZ'i", "menzil / MAR'ım"]
    enemy_missile = ["var mı", "menzil", "ATA sin", "ATA cos", "irtifa farkı", "Mach", "kapanma", "kalan süre",
                     "pitbull", "yenildi"]
    counts = ["rafımda hazır", "düşmanın attığı", "havada düşman füzesi", "havada kendi füzem"]
    own_missile = ["var mı", "Mach", "güdümlü", "pitbull", "yenildi", "hedefe menzil", "hedefe kalan süre",
                   "pitbulla kalan"]
    named_features = ([("kendim", f"ben: {name}") for name in own]
                      + [("düşman uçak", f"düşman: {name}") for name in enemy]
                      + [("düşman füzeleri", f"tehdit {slot + 1} {name}")
                         for slot in range(ENEMY_MISSILE_SLOTS) for name in enemy_missile]
                      + [("füze sayıları", f"sayı: {name}") for name in counts]
                      + [("kendi füzelerim", f"füzem {slot + 1} {name}")
                         for slot in range(OWN_MISSILE_SLOTS) for name in own_missile]
                      + [("son eylem", f"son: {name}") for name in action_names]
                      + [("son itki", f"son itki: {name}") for name in throttle_names])
    if (len(named_features) != observation_size(len(action_names), len(throttle_names))):
        raise ValueError("Gözlem adları gözlem boyuyla uyuşmuyor (observation.py).")
    return named_features


def build_observation(picture, last_action, action_count, time_fraction,
                      cooldown_fraction=0.0, can_fire_now=False, fire_confirm_fraction=0.0,
                      last_throttle=None, throttle_count=0):
    values = (own_features(picture, time_fraction, cooldown_fraction, can_fire_now, fire_confirm_fraction)
              + enemy_aircraft_features(picture)
              + enemy_missile_features(picture)
              + missile_count_features(picture)
              + own_missile_features(picture)
              + last_action_features(last_action, action_count)
              + last_action_features(last_throttle, throttle_count))
    return np.array(values, dtype=np.float32)


# Kendim (14): kinematik + geçen süre + tetik/onay sayacı + yakıt + savaş irtifasına göre irtifa.
def own_features(picture, time_fraction, cooldown_fraction, can_fire_now, fire_confirm_fraction):
    own = picture.own
    roll_rad = math.radians(own.roll_deg)
    combat_altitude_ft = own.altitude_ft if (picture.combat_altitude_ft is None) else picture.combat_altitude_ft
    return [own.altitude_ft / ALTITUDE_SCALE_FT,
            own.mach / MACH_SCALE,
            picture.load_factor_g / picture.profile.max_g,
            math.sin(roll_rad), math.cos(roll_rad),
            climb_sine(own),
            picture.turn_rate_dps / TURN_RATE_SCALE_DPS,
            picture.longitudinal_accel_g,
            float(time_fraction),
            float(cooldown_fraction),
            float(can_fire_now),
            float(fire_confirm_fraction),
            picture.fuel_fraction,
            (own.altitude_ft - combat_altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT]


# Düşman uçak (14): görünürlük + geometri + irtifa farkı + kapanma + radar payı + 4 çekirdek DLZ oranı.
def enemy_aircraft_features(picture):
    if (not picture.has_enemy):
        return [0.0] * ENEMY_AIRCRAFT_SIZE
    ata_rad = math.radians(picture.ata_deg)
    ta_rad = math.radians(picture.ta_deg)
    gimbal_deg = picture.enemy_profile.radar_gimbal_deg
    radar_margin = (gimbal_deg - abs(picture.ta_deg)) / gimbal_deg
    rmax_nm = max(engagement.wez_max_nm(picture.own, picture.enemy), 1e-3)
    my_nez_nm = max(engagement.nez_nm(picture.enemy, picture.own), 1e-3)
    enemy_nez_nm = max(engagement.nez_nm(picture.own, picture.enemy), 1e-3)
    mar_nm = max(engagement.mar_nm(picture.own, picture.enemy), 1e-3)
    rng = picture.range_3d_nm
    return [1.0,
            rng / RANGE_SCALE_NM,
            math.sin(ata_rad), math.cos(ata_rad),
            (picture.enemy.altitude_ft - picture.own.altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT,
            math.sin(ta_rad), math.cos(ta_rad),
            geometry.speed_kt(picture.enemy) / AIRCRAFT_SPEED_SCALE_KT,
            picture.closure_kt / CLOSURE_SCALE_KT,
            radar_margin,
            min(rng / rmax_nm, DLZ_RATIO_CAP),
            min(rng / my_nez_nm, DLZ_RATIO_CAP),
            min(rng / enemy_nez_nm, DLZ_RATIO_CAP),
            min(rng / mar_nm, DLZ_RATIO_CAP)]


# Düşman füzeleri (2 yuva × 10): en yakın TTI'li 2 füze (+ irtifa farkı).
def enemy_missile_features(picture):
    in_flight = [missile for missile in picture.enemy_missiles
                 if (missile.state == "in_flight" and missile.kinematics is not None)]
    by_threat = sorted(in_flight, key=lambda missile: (time_to_go_s(picture.own, missile.kinematics),
                                                       geometry.range_3d_nm(picture.own, missile.kinematics)))
    features = []
    for slot in range(ENEMY_MISSILE_SLOTS):
        if (slot < len(by_threat)):
            missile = by_threat[slot]
            k = missile.kinematics
            ata_rad = math.radians(geometry.ata_deg(picture.own, k))
            is_defeated = engagement.is_missile_defeated(picture.own, k)
            features += [1.0,
                         geometry.range_3d_nm(picture.own, k) / RANGE_SCALE_NM,
                         math.sin(ata_rad), math.cos(ata_rad),
                         (k.altitude_ft - picture.own.altitude_ft) / ALTITUDE_DIFFERENCE_SCALE_FT,
                         k.mach / MISSILE_MACH_SCALE,
                         geometry.closure_kt(picture.own, k) / CLOSURE_SCALE_KT,
                         time_to_go_s(picture.own, k) / TIME_TO_GO_SCALE_S,
                         float(missile.is_active),
                         float(is_defeated)]
        else:
            features += [0.0] * MISSILE_SIZE
    return features


# Füze sayıları (4): rafımdaki hazır, düşmanın attığı, havadaki düşman füzesi, havadaki kendi füzem (/ 6).
def missile_count_features(picture):
    own_ready = sum(1 for m in picture.own_missiles if m.state == "ready")
    enemy_launched = sum(1 for m in picture.enemy_missiles if m.state in FIRED_STATES)
    enemy_in_flight = sum(1 for m in picture.enemy_missiles if m.state == "in_flight")
    own_in_flight = sum(1 for m in picture.own_missiles if m.state == "in_flight")
    return [count / MISSILE_COUNT_SCALE for count in (own_ready, enemy_launched, enemy_in_flight, own_in_flight)]


# Kendi füzelerim (2 yuva × 8): hedefe kalan süreye göre sıralı + pitbulla kalan menzil payı.
def own_missile_features(picture):
    in_flight = [missile for missile in picture.own_missiles
                 if (missile.state == "in_flight" and missile.kinematics is not None)]
    if (picture.has_enemy):
        in_flight = sorted(in_flight, key=lambda missile: time_to_go_s(picture.enemy, missile.kinematics))
    features = []
    for slot in range(OWN_MISSILE_SLOTS):
        if (slot < len(in_flight)):
            missile = in_flight[slot]
            k = missile.kinematics
            is_guided = (missile.guidance_mode in GUIDED_MODES)
            if (picture.has_enemy):
                is_defeated = engagement.is_missile_defeated(picture.enemy, k)
                rng_nm = geometry.range_3d_nm(picture.enemy, k)
                rng = rng_nm / RANGE_SCALE_NM
                tti = time_to_go_s(picture.enemy, k) / TIME_TO_GO_SCALE_S
                pitbull_rem = (0.0 if (missile.is_pitbull)
                               else min(max(rng_nm - engagement.AIM120C_PITBULL_RANGE_NM, 0.0) / PITBULL_MARGIN_SCALE_NM, 1.5))
            else:
                is_defeated, rng, tti, pitbull_rem = False, 0.0, 0.0, 0.0
            features += [1.0, k.mach / MISSILE_MACH_SCALE, float(is_guided), float(missile.is_pitbull),
                         float(is_defeated), rng, tti, pitbull_rem]
        else:
            features += [0.0] * OWN_MISSILE_SIZE
    return features


def last_action_features(last_action, action_count):
    features = [0.0] * action_count
    if (last_action is not None and 0 <= last_action < action_count):
        features[last_action] = 1.0
    return features


def climb_sine(kinematics):
    speed = geometry.speed_kt(kinematics)
    return 0.0 if (speed <= 1e-9) else (-kinematics.velocity_ned_kt[2] / speed)


def time_to_go_s(target, missile_kinematics):
    return min(geometry.time_to_impact_s(target, missile_kinematics), TIME_TO_GO_CAP_S)
