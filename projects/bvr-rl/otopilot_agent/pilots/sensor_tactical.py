"""Sensör-yerel parametrik taktik pilotlar (Katman-1 IOSM çapaları + sınav profilleri).

Tanrı-görüşlü C++ pilotlarının aksine:
  1. Yalnızca kendi sensör paketini görür (`wants_all_packets = False`, sıfır ground-truth sızıntısı).
  2. İki doğal sensör belleği kullanır:
     - ThreatClock : IR-MAWS motor yanması (7.75 s) söndükten sonra 10 NM pitbull RWR'a kadar sessiz süzülme tahmini.
     - TrackBelief : |ATA| > 60° radar kopuşunda dead-reckoning + RWR kerteriz sentezi + saha merkezi (INS bullseye).
  3. RL ajanı ile BİREBİR aynı ayrık eylem uzayında ([9 dönüş × 3 itki × 2 ateş], 2.0 s karar adımı,
     2 adımlı ateş onayı, 10 s bekleme, 0.45 kuru azami itki) uçar — sıfır nicemleme (quantization) kaybı!
  4. Eşikler boyutsuz oranlarla (NEZ / radar menzili) ifade edildiği için Kızılelma'ya doğrudan taşınır.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from bvr_pilots import engagement, geometry
from bvr_pilots.controller import ENGAGEMENT_CHANNELS, engagement_annotations
from bvr_pilots.picture import Picture
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput
from otopilot_agent.agent_pilots import AgentPilot
from otopilot_agent.env.actions import (
    ACTION_COUNT,
    FIRE_INDEX,
    THROTTLE_COUNT,
    TURN_G_LIMITS,
    build_actions,
)
from otopilot_agent.env.scenarios import AMMO_COUNT, DECISION_TICKS, FIRE_CONFIRM_STEPS, FIRE_COOLDOWN_S

GRAVITY_MPS2 = 9.80665
DECISION_DT_S = DECISION_TICKS / 12.0
STRAIGHT_INDEX = len(TURN_G_LIMITS)  # 4 ("düz")
DRY_THROTTLE_VALUES = (0.10, 0.30, 0.45)  # F-16 kuru/askeri tavan: 0.45 (Mach 1.078)


def _wrap_180(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def arena_geometry_nm(
    lat_deg: float,
    lon_deg: float,
    heading_deg: float,
    center_lat_deg: float,
    center_lon_deg: float,
    arena_radius_nm: float,
) -> tuple[float, float, float, float]:
    """Merkezden uzaklık (NM), sınıra marj (NM), merkeze kerteriz (deg) ve göreli açı (deg)."""
    mean_lat = math.radians(0.5 * (lat_deg + center_lat_deg))
    d_north = math.radians(center_lat_deg - lat_deg) * geometry.EARTH_RADIUS_NM
    d_east = math.radians(center_lon_deg - lon_deg) * geometry.EARTH_RADIUS_NM * math.cos(mean_lat)
    dist_nm = math.hypot(d_north, d_east)
    bearing_to_center = math.degrees(math.atan2(d_east, d_north)) if dist_nm > 1e-4 else heading_deg
    rel_angle_deg = _wrap_180(bearing_to_center - heading_deg)
    margin_nm = arena_radius_nm - dist_nm if arena_radius_nm > 0.0 else 999.0
    return dist_nm, margin_nm, bearing_to_center, rel_angle_deg


def heading_to_discrete_turn(
    target_heading_deg: float,
    own_heading_deg: float,
    tas_mps: float,
    max_g: float = 4.0,
    dt_s: float = DECISION_DT_S,
    deadband_deg: float = 4.5,
) -> int:
    """Hedef yönü [0..8] ayrık dönüş eylemine temiz ve titreşimsiz eşler."""
    err_deg = _wrap_180(target_heading_deg - own_heading_deg)
    if abs(err_deg) <= deadband_deg:
        return STRAIGHT_INDEX

    speed = max(float(tas_mps), 100.0)
    candidates: list[tuple[int, float]] = [(STRAIGHT_INDEX, 0.0)]
    for idx_left, g_val in enumerate(TURN_G_LIMITS):
        if g_val > max_g + 0.35:
            continue
        omega_rad_s = GRAVITY_MPS2 * math.sqrt(max(g_val * g_val - 1.0, 0.0)) / speed
        turn_deg = math.degrees(omega_rad_s * dt_s)
        candidates.append((idx_left, -turn_deg))
        candidates.append((ACTION_COUNT - 1 - idx_left, +turn_deg))

    best_idx = STRAIGHT_INDEX
    best_err = abs(err_deg)
    for act_idx, signed_turn in candidates:
        diff = abs(err_deg - signed_turn)
        if diff < best_err:
            best_err = diff
            best_idx = act_idx
    return best_idx


@dataclass(frozen=True)
class SensorDoctrine:
    """Boyutsuz oranlarla tanımlı sensör-yerel BVR doktrini."""

    name: str
    first_shot_nez_ratio: float          # İlk atış menzili / NEZ (örn. 1.55 ≈ 30 NM, 1.05 ≈ 20 NM)
    second_shot_nez_ratio: float         # İkinci (öldürücü) atış menzili / NEZ
    min_shot_nez_ratio: float            # Çok yakın menzil alt sınırı (NM değil NEZ oranı)
    max_in_flight_own: int               # Aynı anda havada tutabileceği en fazla kendi füzesi
    approach_offset_deg: float           # İlk yaklaşma ofset açısı (0 = düz, 40 = yan süzülme)
    crank_deg: float                     # Atış / uzun tehdit sonrası crank ATA (derece, < 60° gimbal)
    beam_deg: float                      # Orta menzil tehdide karşı beam ATA (derece)
    abort_nez_ratio: float               # Yaklaşma sırasında soğuk dönüş eşiği (mesafe / NEZ)
    threat_cold_launch_ratio: float      # Bu NEZ oranının altından atılan tehditte 180° soğuk dön
    threat_beam_launch_ratio: float      # Bu NEZ oranının altından atılan tehditte beam (85–90°) yap
    pump_duration_s: float               # Soğuk kaçış (pump) süresi (saniye)
    recommit_aggression: float           # 0..1: pump bitince ne kadar kararlı geri döner
    wait_enemy_shots_before_press: int   # Bu kadar düşman tehdidi görene kadar mühimmat sakla (attrition)
    hold_first_shot_until_close: bool    # True ise uzak menzilde ateş etme (sessiz pusu)
    support_own_missile_s: float         # Kendi füzesi pitbull olmadan önce en az ne kadar crank desteklesin
    arena_turnback_margin_nm: float      # Saha duvarına bu kadar kala içeri yay çiz (slice-back)
    is_spam_probe: bool = False          # Yalnızca yanlışlama testi için: >34 NM spam + kaçış


TRAIN_DOCTRINES: dict[str, SensorDoctrine] = {
    # 1. Disiplinli Skate: 29-30 NM ilk atış -> 55° crank -> 24 s soğuk pump -> saha içi geri dönüş
    "sn_skate_disciplined": SensorDoctrine(
        name="sn_skate_disciplined",
        first_shot_nez_ratio=1.55,
        second_shot_nez_ratio=1.20,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=10.0,
        crank_deg=54.0,
        beam_deg=86.0,
        abort_nez_ratio=1.18,
        threat_cold_launch_ratio=1.35,
        threat_beam_launch_ratio=1.65,
        pump_duration_s=24.0,
        recommit_aggression=0.70,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=False,
        support_own_missile_s=18.0,
        arena_turnback_margin_nm=14.0,
    ),
    # 2. Çift-Vuruş Baskıcı (Double-Tap Press): 28 NM baskı -> 48° crank / 85° beam ile merkezi koru -> <20 NM 2. atış -> 13 s kısa pump
    "sn_double_tap_press": SensorDoctrine(
        name="sn_double_tap_press",
        first_shot_nez_ratio=1.48,
        second_shot_nez_ratio=1.06,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=15.0,
        crank_deg=48.0,
        beam_deg=86.0,
        abort_nez_ratio=0.88,
        threat_cold_launch_ratio=1.05,
        threat_beam_launch_ratio=1.52,
        pump_duration_s=13.0,
        recommit_aggression=0.95,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=False,
        support_own_missile_s=20.0,
        arena_turnback_margin_nm=10.0,
    ),
    # 3. Sessiz Pusu (Silent Ambush): 30 NM'de IR-MAWS verme! 38° ofsetle yaklaş, >21 NM tehdidi beamle kır -> 20-21 NM sürpriz atış
    "sn_silent_ambush": SensorDoctrine(
        name="sn_silent_ambush",
        first_shot_nez_ratio=1.14,
        second_shot_nez_ratio=1.02,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=38.0,
        crank_deg=55.0,
        beam_deg=88.0,
        abort_nez_ratio=0.88,
        threat_cold_launch_ratio=1.05,
        threat_beam_launch_ratio=1.55,
        pump_duration_s=14.0,
        recommit_aggression=0.92,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=True,
        support_own_missile_s=15.0,
        arena_turnback_margin_nm=10.0,
    ),
    # 4. Aldatmacalı Geri Dönüş (Feint Recommit): 31 NM yoklama -> 11 s kısa sahte soğuk -> 4G ani geri dönüşle NEZ vuruşu
    "sn_feint_recommit": SensorDoctrine(
        name="sn_feint_recommit",
        first_shot_nez_ratio=1.58,
        second_shot_nez_ratio=1.08,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=18.0,
        crank_deg=52.0,
        beam_deg=86.0,
        abort_nez_ratio=1.05,
        threat_cold_launch_ratio=1.15,
        threat_beam_launch_ratio=1.55,
        pump_duration_s=12.0,
        recommit_aggression=0.95,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=False,
        support_own_missile_s=13.0,
        arena_turnback_margin_nm=10.5,
    ),
    # 5. Yıpratıcı Karşı-Atakçı (Attrition Defender): İlk 2 tehdidi beam/kısa drag ile harcat -> <21 NM tam taarruz
    "sn_attrition_defender": SensorDoctrine(
        name="sn_attrition_defender",
        first_shot_nez_ratio=1.18,
        second_shot_nez_ratio=1.04,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=30.0,
        crank_deg=55.0,
        beam_deg=88.0,
        abort_nez_ratio=0.92,
        threat_cold_launch_ratio=1.12,
        threat_beam_launch_ratio=1.62,
        pump_duration_s=16.0,
        recommit_aggression=0.92,
        wait_enemy_shots_before_press=2,
        hold_first_shot_until_close=True,
        support_own_missile_s=16.0,
        arena_turnback_margin_nm=10.5,
    ),
}

EXAM_DOCTRINES: dict[str, SensorDoctrine] = {
    "sn_exam_aggressor": SensorDoctrine(
        name="sn_exam_aggressor",
        first_shot_nez_ratio=1.25,
        second_shot_nez_ratio=1.02,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=22.0,
        crank_deg=50.0,
        beam_deg=86.0,
        abort_nez_ratio=0.90,
        threat_cold_launch_ratio=1.15,
        threat_beam_launch_ratio=1.42,
        pump_duration_s=12.0,
        recommit_aggression=0.92,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=False,
        support_own_missile_s=20.0,
        arena_turnback_margin_nm=12.0,
    ),
    "sn_exam_flanker": SensorDoctrine(
        name="sn_exam_flanker",
        first_shot_nez_ratio=1.28,
        second_shot_nez_ratio=1.05,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=48.0,
        crank_deg=56.0,
        beam_deg=88.0,
        abort_nez_ratio=0.98,
        threat_cold_launch_ratio=1.20,
        threat_beam_launch_ratio=1.50,
        pump_duration_s=18.0,
        recommit_aggression=0.80,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=True,
        support_own_missile_s=18.0,
        arena_turnback_margin_nm=14.0,
    ),
    "sn_exam_conservative": SensorDoctrine(
        name="sn_exam_conservative",
        first_shot_nez_ratio=1.48,
        second_shot_nez_ratio=1.15,
        min_shot_nez_ratio=0.15,
        max_in_flight_own=2,
        approach_offset_deg=12.0,
        crank_deg=56.0,
        beam_deg=88.0,
        abort_nez_ratio=1.12,
        threat_cold_launch_ratio=1.30,
        threat_beam_launch_ratio=1.60,
        pump_duration_s=21.0,
        recommit_aggression=0.75,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=False,
        support_own_missile_s=18.0,
        arena_turnback_margin_nm=14.0,
    ),
}

PROBE_DOCTRINES: dict[str, SensorDoctrine] = {
    # Yalnız yanlışlama Kapı-2 testi: 34-42 NM'den füze boşaltıp kaçan hile probu (eğitime KONULMAZ!)
    "spam_38nm_skate": SensorDoctrine(
        name="spam_38nm_skate",
        first_shot_nez_ratio=2.15,
        second_shot_nez_ratio=1.85,
        min_shot_nez_ratio=0.20,
        max_in_flight_own=4,
        approach_offset_deg=0.0,
        crank_deg=54.0,
        beam_deg=85.0,
        abort_nez_ratio=1.45,
        threat_cold_launch_ratio=1.60,
        threat_beam_launch_ratio=2.00,
        pump_duration_s=30.0,
        recommit_aggression=0.40,
        wait_enemy_shots_before_press=0,
        hold_first_shot_until_close=False,
        support_own_missile_s=12.0,
        arena_turnback_margin_nm=14.0,
        is_spam_probe=True,
    ),
}

TRAIN_SENSOR_PILOT_NAMES = tuple(TRAIN_DOCTRINES.keys())
EXAM_SENSOR_PILOT_NAMES = tuple(EXAM_DOCTRINES.keys())
PROBE_SENSOR_PILOT_NAMES = tuple(PROBE_DOCTRINES.keys())
ALL_SENSOR_PILOT_PROFILES: dict[str, SensorDoctrine] = {
    **TRAIN_DOCTRINES,
    **EXAM_DOCTRINES,
    **PROBE_DOCTRINES,
}


@dataclass
class _TrackedThreat:
    missile_id: str
    first_seen_s: float
    last_seen_s: float
    expiry_s: float
    launch_range_est_nm: float
    launch_nez_ratio: float
    last_bearing_deg: float
    is_pitbull: bool = False
    pitbull_first_s: float | None = None
    pump_started_s: float | None = None
    pump_completed: bool = False


class _ThreatClock:
    """Sensör-yerel füze bellek saati: 7.75 s IR-MAWS sönüşü -> 10 NM pitbull arası sessiz süzülmeyi takip eder.
    Bir tehdit için pump tamamlandığında aynı tehdit sonsuz soğuk döngüyü tekrar tetiklemez."""

    def __init__(self):
        self.threats: dict[str, _TrackedThreat] = {}
        self.total_unique_threats_seen: int = 0

    def update(self, picture: Picture, est_range_nm: float, est_nez_nm: float) -> None:
        now = float(picture.time_s or 0.0)
        for m in picture.enemy_missiles:
            if m.state == "in_flight" and m.missile_id and m.bearing_deg is not None:
                brg = float(m.bearing_deg)
                is_pit = bool(m.is_active or m.source == "rwr_active")
                if m.missile_id not in self.threats:
                    self.total_unique_threats_seen += 1
                    launch_rng = 10.0 if is_pit else max(8.0, min(est_range_nm, 45.0))
                    # 20 NM atış ~28 s, 30 NM atış ~40 s, pitbull (10 NM) ~16 s tehdit penceresi
                    coast_s = 16.0 if is_pit else max(16.0, min(1.30 * launch_rng, 42.0))
                    self.threats[m.missile_id] = _TrackedThreat(
                        missile_id=m.missile_id,
                        first_seen_s=now,
                        last_seen_s=now,
                        expiry_s=now + coast_s,
                        launch_range_est_nm=launch_rng,
                        launch_nez_ratio=launch_rng / max(est_nez_nm, 10.0),
                        last_bearing_deg=brg,
                        is_pitbull=is_pit,
                        pitbull_first_s=now if is_pit else None,
                    )
                else:
                    th = self.threats[m.missile_id]
                    th.last_seen_s = now
                    th.last_bearing_deg = brg
                    if is_pit and not th.is_pitbull:
                        # İlk kez pitbull oldu: kısa acil kaçış hakkı tanı (en fazla 20 s sürer)
                        th.is_pitbull = True
                        th.pitbull_first_s = now
                        th.launch_nez_ratio = min(th.launch_nez_ratio, 0.75)
                        th.expiry_s = max(th.expiry_s, now + 18.0)
                        th.pump_completed = False
                    elif is_pit and th.pitbull_first_s is not None:
                        # Pitbull 22 s geçtiği halde vuramadıysa artık yavaşlamış/yenilmiş füzedir
                        if now - th.pitbull_first_s >= 22.0:
                            th.pump_completed = True
                            th.expiry_s = now

        expired = [mid for mid, th in self.threats.items() if now >= th.expiry_s]
        for mid in expired:
            del self.threats[mid]

    def most_urgent(self, now_s: float) -> _TrackedThreat | None:
        active = [th for th in self.threats.values() if not th.pump_completed]
        if not active:
            return None
        return min(
            active,
            key=lambda th: (0 if th.is_pitbull else 1, th.launch_nez_ratio, th.expiry_s - now_s),
        )


def _jitter_doctrine(doc: SensorDoctrine, rng: random.Random, jitter_pct: float) -> SensorDoctrine:
    if jitter_pct <= 0.0:
        return doc

    def j(val: float, lo: float, hi: float) -> float:
        factor = 1.0 + rng.uniform(-jitter_pct, jitter_pct)
        return max(lo, min(hi, val * factor))

    return replace(
        doc,
        first_shot_nez_ratio=j(doc.first_shot_nez_ratio, 0.95, 2.20),
        second_shot_nez_ratio=j(doc.second_shot_nez_ratio, 0.85, 1.90),
        approach_offset_deg=j(doc.approach_offset_deg, 0.0, 52.0),
        crank_deg=j(doc.crank_deg, 42.0, 57.5),
        beam_deg=j(doc.beam_deg, 78.0, 95.0),
        abort_nez_ratio=j(doc.abort_nez_ratio, 0.82, 1.50),
        threat_cold_launch_ratio=j(doc.threat_cold_launch_ratio, 1.00, 1.65),
        threat_beam_launch_ratio=j(doc.threat_beam_launch_ratio, 1.30, 1.95),
        pump_duration_s=j(doc.pump_duration_s, 8.0, 32.0),
        support_own_missile_s=j(doc.support_own_missile_s, 8.0, 26.0),
    )


class SensorTacticalPilot:
    """Sensör-yerel karar motoru: 2.0 s adımda (turn_idx, thr_idx, fire_idx) üretir."""

    def __init__(
        self,
        doctrine: SensorDoctrine,
        *,
        seed: int = 0,
        jitter_pct: float = 0.0,
        arena_center_lat: float = 59.45,
        arena_center_lon: float = 18.0,
        arena_radius_nm: float = 65.0,
    ):
        self.rng = random.Random(seed)
        self.base_doctrine = doctrine
        self.doctrine = _jitter_doctrine(doctrine, self.rng, jitter_pct)
        self.arena_center_lat = float(arena_center_lat)
        self.arena_center_lon = float(arena_center_lon)
        self.arena_radius_nm = float(arena_radius_nm)

        self.threat_clock = _ThreatClock()
        self.preferred_side: int = 1 if self.rng.random() < 0.5 else -1  # +1: düşman sağda (sola crank), -1: solda
        self.state: str = "APPROACH"
        self.pump_until_s: float = -1.0
        self.pump_threat_id: str | None = None
        self.last_enemy_bearing_deg: float | None = None
        self.last_enemy_range_nm: float = 50.0
        self.last_nez_nm: float = 19.0
        self.shots_committed: int = 0
        self.last_shot_time_s: float = -999.0
        self.fire_latch_steps: int = 0
        self.feint_done: bool = False

    def _estimate_picture(self, picture: Picture) -> tuple[float, float, float, bool]:
        """(enemy_bearing_deg, est_range_nm, est_nez_nm, has_fresh_radar)."""
        own = picture.own
        if picture.enemy_tracked and picture.enemy is not None:
            brg = float(picture.bearing_deg)
            rng_nm = float(picture.range_3d_nm)
            try:
                nez = float(engagement.nez_nm(picture.enemy, own))
                nez = max(14.0, min(nez, 25.0))
            except Exception:
                nez = 19.0
            self.last_enemy_bearing_deg = brg
            self.last_enemy_range_nm = rng_nm
            self.last_nez_nm = nez
            return brg, rng_nm, nez, True

        # Radar kaybı: RWR varsa güncel kerterizi RWR'dan al, menzili dead-reckoning/son ölçümden koru
        if picture.rwr_enemy_active and picture.rwr_enemy_bearing_deg is not None:
            brg = float(picture.rwr_enemy_bearing_deg)
            self.last_enemy_bearing_deg = brg
        elif picture.enemy_estimated is not None:
            brg = float(picture.bearing_deg)
            self.last_enemy_bearing_deg = brg
        elif self.last_enemy_bearing_deg is not None:
            brg = self.last_enemy_bearing_deg
        else:
            _, _, brg, _ = arena_geometry_nm(
                own.lat_deg, own.lon_deg, own.heading_deg,
                self.arena_center_lat, self.arena_center_lon, self.arena_radius_nm,
            )

        rng_nm = float(picture.range_3d_nm) if picture.enemy_estimated is not None else self.last_enemy_range_nm
        rng_nm = max(5.0, min(rng_nm, 120.0))
        self.last_enemy_range_nm = rng_nm
        return brg, rng_nm, self.last_nez_nm, False

    def _pick_safe_side_for_arena(self, own_hdg: float, ref_bearing: float, offset_deg: float, bearing_to_center: float) -> float:
        """İki simetrik yön (ref_bearing ± offset) arasından saha merkezine daha yakın olanı seçer."""
        h_plus = _wrap_180(ref_bearing + offset_deg)
        h_minus = _wrap_180(ref_bearing - offset_deg)
        err_plus = abs(_wrap_180(bearing_to_center - h_plus))
        err_minus = abs(_wrap_180(bearing_to_center - h_minus))
        if err_plus + 8.0 < err_minus:
            self.preferred_side = -1
            return h_plus
        if err_minus + 8.0 < err_plus:
            self.preferred_side = 1
            return h_minus
        return h_minus if self.preferred_side > 0 else h_plus

    def select_action(
        self,
        picture: Picture,
        can_fire_now: bool,
        fire_confirm_steps: int = FIRE_CONFIRM_STEPS,
    ) -> tuple[int, int, int, str]:
        """Tek karar adımında (turn_idx, thr_idx, fire_idx, state_label) döndürür."""
        now = float(picture.time_s or 0.0)
        own = picture.own
        doc = self.doctrine
        tas_mps = own.tas_kt * geometry.METERS_PER_NM / geometry.SECONDS_PER_HOUR

        brg, rng_nm, nez_nm, is_tracked = self._estimate_picture(picture)
        self.threat_clock.update(picture, rng_nm, nez_nm)
        urgent = self.threat_clock.most_urgent(now)

        own_in_flight = [m for m in picture.own_missiles if m.state == "in_flight"]
        own_ready = sum(1 for m in picture.own_missiles if m.state == "ready")
        needs_datalink = any(
            (not m.is_pitbull) and (m.guidance_mode == "datalink") and (m.flight_time_s < doc.support_own_missile_s)
            for m in own_in_flight
        )

        dist_c, margin_nm, brg_center, _ = arena_geometry_nm(
            own.lat_deg, own.lon_deg, own.heading_deg,
            self.arena_center_lat, self.arena_center_lon, self.arena_radius_nm,
        )
        eff_margin = min(doc.arena_turnback_margin_nm, 0.24 * self.arena_radius_nm) if self.arena_radius_nm > 0.0 else 0.0
        near_wall = self.arena_radius_nm > 0.0 and margin_nm <= eff_margin
        critical_wall = self.arena_radius_nm > 0.0 and margin_nm <= max(5.5, eff_margin * 0.55)

        # Süresi dolan soğuk pump'ı o tehdit için tamamlandı işaretle (aynı füzeye tekrar kaçma!)
        if self.pump_until_s > 0.0 and now >= self.pump_until_s:
            if self.pump_threat_id and self.pump_threat_id in self.threat_clock.threats:
                self.threat_clock.threats[self.pump_threat_id].pump_completed = True
            self.pump_until_s = -1.0
            self.pump_threat_id = None
            urgent = self.threat_clock.most_urgent(now)

        rng_ratio = rng_nm / max(nez_nm, 10.0)
        threats_seen = self.threat_clock.total_unique_threats_seen

        # --- 1. ATEŞ KARARI (Sadece canlı radar kilidi + geçerli menzil + doktrin disiplini) ---
        want_fire = False
        if can_fire_now and is_tracked and own_ready > 0 and len(own_in_flight) < doc.max_in_flight_own:
            if doc.is_spam_probe:
                want_fire = (rng_nm <= 43.0) and (rng_ratio >= doc.min_shot_nez_ratio)
            else:
                # Yıpratıcı (attrition) doktrin: rakip yeterince füze atana kadar çok yakın değilse bekle
                attrition_wait = (
                    doc.wait_enemy_shots_before_press > 0
                    and threats_seen < doc.wait_enemy_shots_before_press
                    and rng_ratio > 1.08
                )
                if not attrition_wait and rng_ratio >= doc.min_shot_nez_ratio:
                    if self.shots_committed == 0:
                        shot_limit = doc.first_shot_nez_ratio
                    else:
                        shot_limit = doc.second_shot_nez_ratio
                    # Rakip soğuk kaçıyorsa (|TA| > 125°) sadece gerçek NEZ/stern-chase sınırından at!
                    enemy_cold = abs(picture.ta_deg) > 125.0
                    if enemy_cold:
                        shot_limit = min(shot_limit, 0.85)
                    if rng_ratio <= shot_limit and abs(picture.ata_deg) <= 56.0:
                        want_fire = True

        if want_fire and self.fire_latch_steps <= 0:
            self.fire_latch_steps = fire_confirm_steps

        if can_fire_now and is_tracked and self.fire_latch_steps > 0:
            fire_idx = FIRE_INDEX
            self.fire_latch_steps -= 1
            if self.fire_latch_steps == 0:
                self.shots_committed += 1
                self.last_shot_time_s = now
        else:
            fire_idx = 0
            if not can_fire_now or not is_tracked:
                self.fire_latch_steps = 0

        # --- 2. TAKTİK DURUM VE HEDEF YÖN SEÇİMİ ---
        target_hdg = brg
        max_g = 4.0
        thr_idx = THROTTLE_COUNT - 1  # Kuru askeri güç (0.45)

        # Winchester (hiç füze kalmadı ve havada da yok): saha içinde güvenli kalarak hayatta kal
        if own_ready == 0 and not own_in_flight:
            self.state = "WINCHESTER_SURVIVE"
            if critical_wall:
                target_hdg = brg_center
                max_g = 4.0
            elif urgent is not None:
                away = _wrap_180(urgent.last_bearing_deg + 180.0)
                if near_wall:
                    # Duvara yaklaşırken tehdit eksenine dik (beam) içeri yay çiz
                    target_hdg = self._pick_safe_side_for_arena(own.heading_deg, urgent.last_bearing_deg, 92.0, brg_center)
                else:
                    target_hdg = away
                max_g = 4.0
            else:
                # Saha içinde merkeze doğru yumuşak yörünge (asla duvardan çıkma)
                if dist_c > self.arena_radius_nm * 0.55:
                    target_hdg = brg_center
                else:
                    target_hdg = self._pick_safe_side_for_arena(own.heading_deg, brg, 115.0, brg_center)
                max_g = 3.0

        # Acil saha duvarı dönüşü: hiçbir durumda sahayı terk etme!
        elif critical_wall:
            self.state = "ARENA_SLICEBACK"
            # Tehdit varsa tehdide dik içeri yay, yoksa merkeze keskin dönüş
            if urgent is not None:
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, urgent.last_bearing_deg, 88.0, brg_center)
            else:
                target_hdg = brg_center
            max_g = 4.0

        # Aktif soğuk pump fazı devam ediyorsa (duvara çarpmadan)
        elif now < self.pump_until_s and not near_wall:
            self.state = "COLD_PUMP"
            ref_brg = urgent.last_bearing_deg if urgent is not None else brg
            target_hdg = _wrap_180(ref_brg + 180.0)
            max_g = 4.0

        # Aktif veya sessiz süzülen tehdit var (ThreatClock)
        elif urgent is not None:
            th_brg = urgent.last_bearing_deg
            # Pitbull RWR veya yakından atılmış tehdit -> 180° Soğuk Pump (duvar yakınsa 90° içeri beam)
            if urgent.is_pitbull or urgent.launch_nez_ratio <= doc.threat_cold_launch_ratio:
                if near_wall:
                    self.state = "WALL_BEAM_DEF"
                    target_hdg = self._pick_safe_side_for_arena(own.heading_deg, th_brg, 90.0, brg_center)
                    max_g = 4.0
                else:
                    self.state = "COLD_PUMP"
                    pump_dur = doc.pump_duration_s
                    if doc.name == "sn_feint_recommit" and not self.feint_done and not urgent.is_pitbull:
                        pump_dur = min(pump_dur, 11.0)
                        self.feint_done = True
                    elif urgent.is_pitbull:
                        pump_dur = min(pump_dur, 14.0)
                    self.pump_until_s = now + pump_dur
                    self.pump_threat_id = urgent.missile_id
                    urgent.pump_started_s = now
                    target_hdg = _wrap_180(th_brg + 180.0)
                    max_g = 4.0
            # Orta menzil tehdit -> Beam (85-90°) — füzenin enerjisini yak ama mesafeyi koru!
            elif urgent.launch_nez_ratio <= doc.threat_beam_launch_ratio and not needs_datalink:
                self.state = "BEAM_DEF"
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, th_brg, doc.beam_deg, brg_center)
                max_g = 4.0
            # Uzun menzil tehdit (>28 NM) -> Sert Savunma Tabanı: ASLA düz uçma, en az 50-56° Crank!
            else:
                self.state = "CRANK_DEF"
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, brg, doc.crank_deg, brg_center)
                max_g = 3.0 if needs_datalink else 4.0

        # Spam probu ateş ettikten hemen sonra soğuk döner
        elif doc.is_spam_probe and self.shots_committed >= 2 and not near_wall:
            self.state = "SPAM_RUN"
            self.pump_until_s = max(self.pump_until_s, now + doc.pump_duration_s)
            target_hdg = _wrap_180(brg + 180.0)
            max_g = 4.0

        # Atış sonrası kendi füzesini datalink ile destekle (Crank)
        elif needs_datalink and is_tracked:
            if rng_ratio <= doc.abort_nez_ratio and not near_wall:
                self.state = "ABORT_PUMP"
                self.pump_until_s = max(self.pump_until_s, now + doc.pump_duration_s)
                target_hdg = _wrap_180(brg + 180.0)
                max_g = 4.0
            else:
                self.state = "CRANK_SUPPORT"
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, brg, doc.crank_deg, brg_center)
                max_g = 2.0

        # Kendi füzesi uçuyorken abort çizgisine gelindiyse (ör. skate disiplini)
        elif rng_ratio <= doc.abort_nez_ratio and (self.shots_committed > 0 or doc.abort_nez_ratio >= 1.15) and not near_wall:
            self.state = "MAR_PUMP"
            self.pump_until_s = max(self.pump_until_s, now + doc.pump_duration_s)
            target_hdg = _wrap_180(brg + 180.0)
            max_g = 4.0

        # Radar kayıpsa (pump bitti / geri dönüş zamanı): son bilinen hedefe veya RWR'a 4G recommit!
        elif not is_tracked:
            self.state = "RECOMMIT_SEARCH"
            target_hdg = brg
            max_g = 4.0

        # Yaklaşma / Baskı / Pusu fazı
        else:
            if self.fire_latch_steps > 0:
                # Atış onaylanırken hedefi gimbal ortasında rahat tut
                self.state = "FIRE_ALIGN"
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, brg, min(25.0, doc.approach_offset_deg), brg_center)
                max_g = 3.0
            elif rng_ratio <= doc.second_shot_nez_ratio + 0.15:
                self.state = "PRESS_NEZ"
                offset = min(20.0, doc.approach_offset_deg * 0.5)
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, brg, offset, brg_center)
                max_g = 4.0
            else:
                self.state = "APPROACH"
                target_hdg = self._pick_safe_side_for_arena(own.heading_deg, brg, doc.approach_offset_deg, brg_center)
                max_g = 3.0

        # Düşük enerji koruması (0.58 Mach altı sert dönüşü yumuşat)
        if own.mach < 0.62 and max_g > 3.0:
            max_g = 3.0

        turn_idx = heading_to_discrete_turn(
            target_heading_deg=target_hdg,
            own_heading_deg=own.heading_deg,
            tas_mps=tas_mps,
            max_g=max_g,
        )
        return turn_idx, thr_idx, fire_idx, self.state


class SensorTacticalController(Controller):
    """SensorTacticalPilot'u bvr-sim Session'a bağlayan sensör-yerel kontrolcü (isteğe bağlı BC geçiş kaydıyla)."""

    wants_all_packets = False
    decision_every_ticks = 1

    def __init__(
        self,
        aircraft_id: str,
        profile_name: str = "sn_skate_disciplined",
        *,
        seed: int = 0,
        jitter_pct: float = 0.0,
        decision_ticks: int = DECISION_TICKS,
        fire_cooldown_s: float = FIRE_COOLDOWN_S,
        fire_confirm_steps: int = FIRE_CONFIRM_STEPS,
        ammo: int = AMMO_COUNT,
        dead_reckon_max_s: float = 30.0,
        throttle_values: tuple[float, ...] = DRY_THROTTLE_VALUES,
        arena_center_lat: float = 59.45,
        arena_center_lon: float = 18.0,
        arena_radius_nm: float = 65.0,
        record_annotations: bool = False,
    ):
        if profile_name not in ALL_SENSOR_PILOT_PROFILES:
            raise ValueError(f"Bilinmeyen sensör-yerel pilot profili: {profile_name}")
        self.aircraft_ids = (aircraft_id,)
        self.profile_name = profile_name
        self.decision_ticks = int(decision_ticks)
        self.fire_confirm_steps = int(fire_confirm_steps)
        self.ammo = int(ammo)
        self.dead_reckon_max_s = float(dead_reckon_max_s)
        self.record_annotations = bool(record_annotations)

        self.pilot = SensorTacticalPilot(
            ALL_SENSOR_PILOT_PROFILES[profile_name],
            seed=seed,
            jitter_pct=jitter_pct,
            arena_center_lat=arena_center_lat,
            arena_center_lon=arena_center_lon,
            arena_radius_nm=arena_radius_nm,
        )
        self.agent_pilot = AgentPilot(
            build_actions(),
            fire_cooldown_s=fire_cooldown_s,
            fire_confirm_steps=fire_confirm_steps,
            throttle_values=throttle_values,
        )
        self.picture: Picture | None = None
        self.last_state_label: str = "APPROACH"
        self.action_counter: Counter[int] = Counter()
        self.shot_ranges_nm: list[float] = []
        self._last_launch_count: int = 0

    def start(self, hello, packets):
        aid = self.aircraft_ids[0]
        aircraft_types = {a["id"]: a["type"] for a in hello["aircraft"]}
        self.picture = Picture(self.ammo, aircraft_types, dead_reckon_max_s=self.dead_reckon_max_s)
        self.picture.update(packets[aid], 0.0)
        channels = {aid: list(ENGAGEMENT_CHANNELS)} if self.record_annotations else {}
        return {
            aid: ControllerInfo(
                name=self.profile_name,
                kind="python",
                version="6.1",
                decision_every_ticks=1,
                channels=channels,
            )
        }

    def decide(self, tick, time_s, packets):
        aid = self.aircraft_ids[0]
        self.picture.update(packets[aid], time_s)
        self.agent_pilot.on_step(self.picture)
        if len(self.agent_pilot.launches) > self._last_launch_count:
            for launch in self.agent_pilot.launches[self._last_launch_count:]:
                rng = getattr(launch, "range_nm", None)
                if rng is not None:
                    self.shot_ranges_nm.append(float(rng))
            self._last_launch_count = len(self.agent_pilot.launches)

        if tick % self.decision_ticks == 0:
            can_fire_now = self.agent_pilot.can_fire_now(self.picture)
            turn_idx, thr_idx, fire_idx, st_label = self.pilot.select_action(
                self.picture,
                can_fire_now=can_fire_now,
                fire_confirm_steps=self.fire_confirm_steps,
            )
            self.last_state_label = st_label
            self.agent_pilot.select(turn_idx, thr_idx, fire_idx)
            self.action_counter[turn_idx] += 1

        decision = self.agent_pilot.decide(self.picture)
        flight = {k: v for k, v in decision.command.to_sim(aid).items() if k != "id"}
        launch = [{"target_id": decision.fire_target_id}] if decision.fire_target_id else []
        annotations = {}
        if self.record_annotations:
            annotations = {
                **engagement_annotations(self.picture),
                "state": self.last_state_label,
                "phase": decision.phase,
                "decision": decision.decision,
            }
        return {aid: ControllerOutput(flight=flight, launch=launch, annotations=annotations)}

    def finish(self, tick, outcome):
        pass


def make_sensor_pilot_controller(
    side: str,
    profile_name: str = "sn_skate_disciplined",
    *,
    seed: int = 0,
    jitter_pct: float = 0.0,
    arena_center_lat: float = 59.45,
    arena_center_lon: float = 18.0,
    arena_radius_nm: float = 65.0,
    dead_reckon_max_s: float = 30.0,
    record_annotations: bool = False,
) -> SensorTacticalController:
    return SensorTacticalController(
        side,
        profile_name=profile_name,
        seed=seed,
        jitter_pct=jitter_pct,
        arena_center_lat=arena_center_lat,
        arena_center_lon=arena_center_lon,
        arena_radius_nm=arena_radius_nm,
        dead_reckon_max_s=dead_reckon_max_s,
        record_annotations=record_annotations,
    )
