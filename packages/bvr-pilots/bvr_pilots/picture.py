"""Bir uçağın bölüm boyunca dünya görüntüsü: C++ model/picture.hpp + world.cpp'nin geometri kısmının karşılığı.
Her tick update(paket) ile güncellenir. Füze yuvaları tickler arasında hafıza tutar:
  own_missiles   : yuva = kendi silah slotum (paketteki weapons listesi slot sıralı)
  enemy_missiles : yuva = bana atılan k'ıncı görülen/uyarılan füze (missile_id yuvaya bağlamak için; ajana gitmez)
Sensörlü kipte (world.sensors=true):
  - Düşman radardan çıkınca (tracked=False) son bilinen konum sabit hızla en fazla dead_reckon_max_s kadar ilerletilir.
  - RWR (packet["rwr"]) ve yön-bazlı füze uyarıları (kinematics=None, bearing_deg) sıfır sızıntıyla işlenir.
"""
import math
from dataclasses import dataclass

from bvr_pilots import geometry
from bvr_pilots.geometry import Kinematics
from bvr_pilots.profiles import aircraft_profile

DEFAULT_DEAD_RECKON_MAX_S = 30.0


@dataclass
class OwnMissile:
    slot: int
    state: str = "none"              # none (bu slotta füze yok) / ready / in_flight / ended
    guidance_mode: str = "none"      # none / datalink / inertial / seeker
    is_pitbull: bool = False
    flight_time_s: float = 0.0
    target_id: str | None = None
    outcome: str | None = None       # hit / lost (ended olunca)
    kinematics: Kinematics | None = None
    has_lost_datalink: bool = False  # pitbull'dan önce datalink'ten ataletsel güdüme düştü mü (bir kez olunca kalır)


@dataclass
class EnemyMissile:
    slot: int
    missile_id: str | None = None    # sim kimliği, örn. red/missile/0
    state: str = "unseen"            # unseen / in_flight / silent / ended
    source: str = "truth"            # truth / rwr_active / maw_boost
    is_active: bool = False          # pitbull: kendi arayıcısıyla güdülüyor
    flight_time_s: float = 0.0
    bearing_deg: float | None = None # sensörlü kipte 360° kerteriz (mesafe/hız yok)
    first_warned_time_s: float | None = None
    warning_age_s: float = 0.0
    kinematics: Kinematics | None = None
    acceleration_kt_s: float = 0.0   # hız değişimi (yalnız truth kipte; sensörlü kipte 0)
    previous_speed_kt: float = 0.0
    outcome: str | None = None       # hit / lost (ended olunca)


def _dead_reckon_kinematics(last: Kinematics, age_s: float, max_s: float) -> Kinematics:
    """Son radar ölçümünü sabit hız vektörüyle en fazla max_s saniye düz ilerletir (irtifa korunur)."""
    dt = min(max(0.0, float(age_s)), max(0.0, float(max_s)))
    if dt <= 1e-6:
        return last
    vn_kt, ve_kt, _ = last.velocity_ned_kt
    d_north_nm = vn_kt * (dt / 3600.0)
    d_east_nm = ve_kt * (dt / 3600.0)
    cos_lat = max(math.cos(math.radians(last.lat_deg)), 1e-4)
    return Kinematics(
        lat_deg=last.lat_deg + d_north_nm / 60.0,
        lon_deg=last.lon_deg + d_east_nm / (60.0 * cos_lat),
        altitude_ft=last.altitude_ft,
        heading_deg=last.heading_deg,
        pitch_deg=last.pitch_deg,
        roll_deg=last.roll_deg,
        tas_kt=last.tas_kt,
        mach=last.mach,
        velocity_ned_kt=last.velocity_ned_kt,
    )


class Picture:
    # aircraft_types: {uçak id: tip}, senaryodan. Düşmanın profili (radar gimbal'i) buradan bulunur.
    def __init__(self, max_missile_slots, aircraft_types, dead_reckon_max_s=DEFAULT_DEAD_RECKON_MAX_S):
        self.max_missile_slots = max_missile_slots
        self.aircraft_types = aircraft_types
        self.dead_reckon_max_s = float(dead_reckon_max_s)
        self.own_id = None
        self.profile = None                # AircraftProfile: paketteki uçak tipinden (C++'ta hello'daki tip)
        self.own = None                    # Kinematics
        self.health = 1
        self.load_factor_g = 1.0           # paketten: yediğim g (JSBSim gövde normal yükü)
        self.turn_rate_dps = 0.0           # paketten: heading değişim hızı, + sağa
        self.longitudinal_accel_g = 0.0    # paketten: gövde ekseni boyunca ivme, g
        self.fuel_kg = 0.0                 # paketten: kalan yakıt, kg
        self.initial_fuel_kg = None        # ilk paketteki başlangıç yakıtı, kg (yakıt oranı için)
        self.time_s = None                 # son paketin zamanı: füze ivmesinin süre farkı için
        self.applied_command = None        # sim'in son uyguladığı komut (paket biçimi, SI); manevralar buradan başlar
        self.events = []                   # son step'in olayları
        self.enemy_id = None
        self.enemy = None                  # Kinematics (son radar ölçümü); hiç görülmediyse None
        self.enemy_estimated = None        # Kinematics: canlıysa enemy, kayıpsa sabit hızlı dead-reckoning
        self.enemy_tracked = False         # hedef şu an aktif radar izinde ve hayatta mı (contacts → tracked)
        self.enemy_track_age_s = math.inf  # son taze radar ölçümünden beri geçen süre (s)
        self.enemy_profile = None          # AircraftProfile: düşmanın tipinden
        self.rwr_enemy_active = False      # sensörlü kipte: düşman radarı bizi görüyor/tarıyor mu?
        self.rwr_enemy_bearing_deg = None  # sensörlü kipte: düşman RWR 360° kerterizi
        self.range_2d_nm = 0.0             # aşağıdaki alanlar enemy_estimated üzerinden hesaplanır
        self.range_3d_nm = 0.0
        self.bearing_deg = 0.0
        self.ata_deg = 0.0
        self.ta_deg = 0.0
        self.los_nm = (0.0, 0.0, 0.0)
        self.closure_kt = 0.0
        self.enemy_closure_kt = 0.0
        self.los_rate_deg_s = 0.0
        self.enemy_velocity_ned_kt = (0.0, 0.0, 0.0)
        self.own_missiles = [OwnMissile(slot) for slot in range(max_missile_slots)]
        self.enemy_missiles = [EnemyMissile(slot) for slot in range(max_missile_slots)]
        self.escape_missile_id = None      # pilotun kaçtığı füze (NormalPilot her tick seçer); None: en kısa TTI'li füze
        self.combat_altitude_ft = None     # savaş irtifası: ilk paketteki irtifa (manevralar out dışında buraya döner)

    @property
    def has_enemy(self):
        return (self.enemy_estimated is not None) or (self.enemy is not None)

    @property
    def primary_threat(self):
        """Manevraların kaçtığı füze (truth kipte kinematiği olanlar arasından en kısa TTI'li)."""
        in_flight = [m for m in self.enemy_missiles if m.state == "in_flight" and m.kinematics is not None]
        chosen = [m for m in in_flight if m.missile_id == self.escape_missile_id]
        threat = min(in_flight, key=lambda m: geometry.time_to_impact_s(self.own, m.kinematics), default=None)
        if chosen:
            threat = chosen[0]
        return threat

    @property
    def fuel_fraction(self):
        """Kalan yakıt oranı (0..1); başlangıç yakıtı bilinmiyorsa 1.0."""
        if self.initial_fuel_kg is None or self.initial_fuel_kg <= 0.0:
            return 1.0
        return max(0.0, min(self.fuel_kg / self.initial_fuel_kg, 1.0))

    # Her tick koşucu çağırır. time_s: bu paketin zamanı (füze ivmesi iki tick arasındaki farktan hesaplanır).
    def update(self, packet, time_s):
        previous_time_s = self.time_s
        self.time_s = time_s
        own = packet["own"]
        self.own_id = own["id"]
        self.profile = aircraft_profile(own["type"])
        self.own = Kinematics.from_packet(own["kinematics"])
        if self.combat_altitude_ft is None:
            self.combat_altitude_ft = self.own.altitude_ft
        self.health = own["health"]
        self.load_factor_g = own["load_factor_g"]
        self.turn_rate_dps = own["turn_rate_dps"]
        self.longitudinal_accel_g = own["longitudinal_accel_g"]
        self.fuel_kg = float(own.get("fuel_kg", 0.0))
        if self.initial_fuel_kg is None and self.fuel_kg > 0.0:
            self.initial_fuel_kg = self.fuel_kg
        self.applied_command = own["applied_command"]
        self.events = packet["events"]
        self._update_rwr(packet.get("rwr", ()))
        self._update_enemy(packet["contacts"])
        self._update_own_missiles(packet["weapons"])
        self._update_enemy_missiles(packet["warnings"], previous_time_s)

    def _update_rwr(self, rwr_list):
        if rwr_list:
            self.rwr_enemy_active = True
            self.rwr_enemy_bearing_deg = float(rwr_list[0]["bearing_deg"])
        else:
            self.rwr_enemy_active = False
            self.rwr_enemy_bearing_deg = None

    def _update_enemy(self, contacts):
        """1v1: ilk iz düşmandır. Sensörlü kipte tracked=False ise sabit hızlı dead-reckoning uygulanır."""
        self.enemy = None
        self.enemy_estimated = None
        self.enemy_tracked = False
        self.enemy_track_age_s = math.inf
        if contacts:
            contact = contacts[0]
            self.enemy_id = contact["id"]
            self.enemy_tracked = bool(contact.get("tracked", True))
            self.enemy_track_age_s = max(0.0, float(contact.get("age_s", 0.0)))
            self.enemy_profile = aircraft_profile(self.aircraft_types[self.enemy_id])
            self.enemy = Kinematics.from_packet(contact["kinematics"])
            self.enemy_estimated = (
                self.enemy
                if self.enemy_tracked or self.enemy_track_age_s <= 1e-6
                else _dead_reckon_kinematics(self.enemy, self.enemy_track_age_s, self.dead_reckon_max_s)
            )
            est = self.enemy_estimated
            self.range_2d_nm = geometry.range_2d_nm(self.own, est)
            self.range_3d_nm = geometry.range_3d_nm(self.own, est)
            self.bearing_deg = geometry.bearing_deg(self.own, est)
            self.ata_deg = geometry.ata_deg(self.own, est)
            self.ta_deg = geometry.ta_deg(self.own, est)
            self.los_nm = geometry.los_nm(self.own, est)
            self.closure_kt = geometry.closure_kt(self.own, est)
            self.enemy_closure_kt = geometry.other_closure_kt(self.own, est)
            self.los_rate_deg_s = geometry.los_rate_deg_s(self.own, est)
            self.enemy_velocity_ned_kt = est.velocity_ned_kt

    def _update_own_missiles(self, weapons):
        if len(weapons) > self.max_missile_slots:
            raise ValueError(f"{self.own_id}: {len(weapons)} füze var, yuva sınırı {self.max_missile_slots} (config max_missile_slots).")
        for weapon in weapons:
            missile = self.own_missiles[weapon["slot"]]
            previous_guidance_mode = missile.guidance_mode
            missile.state = weapon["state"]
            missile.guidance_mode = weapon["guidance_mode"]
            missile.is_pitbull = weapon["is_pitbull"]
            missile.flight_time_s = weapon["flight_time_s"] or 0.0      # hazırken None
            missile.target_id = weapon["target_id"]
            missile.outcome = weapon["outcome"]
            missile.kinematics = Kinematics.from_packet(weapon["kinematics"]) if weapon["kinematics"] else None
            is_datalink_lost = previous_guidance_mode == "datalink" and missile.guidance_mode == "inertial"
            missile.has_lost_datalink = missile.has_lost_datalink or is_datalink_lost

    # Uyarıdaki füzeyi kendi yuvasına yaz; truth kipte kinematik/ivme, sensörlü kipte yalnız bearing_deg + uyarı süresi.
    def _update_enemy_missiles(self, warnings, previous_time_s):
        warned_ids = {warning["missile_id"] for warning in warnings}
        for warning in warnings:
            missile = self._enemy_slot_for(warning["missile_id"])
            was_in_flight = missile.state == "in_flight"
            prev_source = missile.source
            missile.state = "in_flight"
            missile.source = str(warning.get("source", "truth"))
            missile.is_active = bool(warning["is_active"])
            if not was_in_flight or missile.first_warned_time_s is None or prev_source != missile.source:
                missile.first_warned_time_s = self.time_s
            missile.warning_age_s = max(0.0, float(self.time_s - missile.first_warned_time_s))

            raw_kin = warning.get("kinematics")
            if raw_kin is not None:
                missile.flight_time_s = float(warning.get("flight_time_s") or 0.0)
                missile.kinematics = Kinematics.from_packet(raw_kin)
                missile.bearing_deg = geometry.bearing_deg(self.own, missile.kinematics)
                speed_kt = geometry.speed_kt(missile.kinematics)
                missile.acceleration_kt_s = 0.0
                if was_in_flight and previous_time_s is not None and self.time_s > previous_time_s:
                    missile.acceleration_kt_s = (speed_kt - missile.previous_speed_kt) / (self.time_s - previous_time_s)
                missile.previous_speed_kt = speed_kt
            else:
                missile.flight_time_s = 0.0
                missile.kinematics = None
                missile.bearing_deg = float(warning["bearing_deg"]) if warning.get("bearing_deg") is not None else None
                missile.acceleration_kt_s = 0.0
                missile.previous_speed_kt = 0.0

        hit_missile_ids = {event["missile_id"] for event in self.events if event["type"] == "hit_received"}
        for missile in self.enemy_missiles:
            if missile.state == "in_flight" and missile.missile_id not in warned_ids:
                if missile.source == "truth":
                    missile.state = "ended"
                    missile.outcome = "hit" if (missile.missile_id in hit_missile_ids) else "lost"
                else:
                    # Sensörlü kipte uyarı kesildi (motor söndü veya pitbull kilit kaybetti): tekrar aktifleşirse aynı slot kullanılır
                    missile.state = "ended" if (missile.missile_id in hit_missile_ids) else "silent"
                    missile.outcome = "hit" if (missile.missile_id in hit_missile_ids) else None
                    missile.is_active = False
                    missile.bearing_deg = None
                    missile.first_warned_time_s = None
                    missile.warning_age_s = 0.0

    def _enemy_slot_for(self, missile_id):
        known = [m for m in self.enemy_missiles if m.missile_id == missile_id]
        unseen = [m for m in self.enemy_missiles if m.state == "unseen"]
        if not known and not unseen:
            raise ValueError(f"{self.own_id}: düşman füzesi için boş yuva yok (config max_missile_slots).")
        slot_missile = known[0] if known else unseen[0]
        slot_missile.missile_id = missile_id
        return slot_missile
