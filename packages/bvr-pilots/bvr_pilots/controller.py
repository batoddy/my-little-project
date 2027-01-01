"""Python pilotunu simülatörün kontrolcü arayüzüne (bvr_protocol.controller) bağlar ve sime verilebilecek hazır kontrolcüler.

PilotController: protokol paketinden Picture kurar, pilotun kararını uçuş komutu + atış + kanal değerlerine çevirir.
  channels : kayda yazılacak kanallar (varsayılan: durum, manevra, karar); angajman kanalları (WEZ, NEZ, MAR, DR, DOR,
             Stern WEZ: ENGAGEMENT_CHANNELS) her zaman eklenir
  annotate : karar → {kanal: değer}; kayıt yoksa hiç çağrılmaz (eğitim hızı)
operator_controller: sim'in main.py'si için fabrika (--controller red=operator).
pilot_controller   : sim'in main.py'si için fabrika: pilot dosyasından kurallı pilot (--controller red=pilot:pilot_v4.1).
"""
import math

import numpy as np

from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput
from bvr_pilots import engagement
from bvr_pilots.operator import OperatorPilot
from bvr_pilots.pilot_file import pilot_from_file
from bvr_pilots.picture import Picture

GROUP_DECISION = "karar"
DECISION_CHANNELS = (
    dict(key="state", type="text", label="Durum", group=GROUP_DECISION),
    dict(key="phase", type="text", label="Manevra", group=GROUP_DECISION),
    dict(key="decision", type="text", label="Karar", group=GROUP_DECISION),
)
DEFAULT_MISSILE_SLOTS = 6   # Picture'ın tuttuğu füze yuvası sayısı (senaryodaki en çok füze)


def _ring(key, label, style, center):
    return dict(key=key, type="ring", unit="NM", label=label, group="geometri", center=center, style=style)


# Angajman geometrisi: C++ otopilotun kanallarıyla aynı ad, tür ve stil (io/calculation_writer.cpp); görüntüleyici
# halkaları bunlardan çizer. TR ve MSR Python'da hesaplanmıyor.
ENGAGEMENT_CHANNELS = (
    dict(key="wez_min_range_nm", type="number", unit="NM", label="WEZ en az", group="angajman"),
    dict(key="enemy_in_my_wez", type="flag", label="Düşman WEZ'imde", group="angajman"),
    dict(key="me_in_enemy_wez", type="flag", label="Ben düşman WEZ'inde", group="angajman"),
    dict(key="enemy_radar_tracked", type="flag", label="Hedef radarda", group="angajman"),
    _ring("wez_max_range_nm", "WEZ", "wez", "self"),
    _ring("stern_wez_nm", "Stern WEZ", "stern_wez", "target"),
    _ring("nez_nm", "NEZ", "nez", "target"),
    _ring("mar_nm", "MAR", "mar", "target"),
    _ring("dr_nm", "DR", "dr", "target"),
    _ring("dor_nm", "DOR", "dor", "target"),
    dict(key="radar_range_nm", type="number", unit="NM", label="Radar menzili", group="geometri"),
    dict(key="radar_gimbal_deg", type="number", unit="deg", label="Radar yarım açısı", group="geometri"),
    dict(key="radar", type="cone", center="self", range_key="radar_range_nm", half_angle_key="radar_gimbal_deg",
         label="Radar", group="geometri"),
)


# Kararın kanal değerleri: durum, manevra, karar metni. Boş metin ("") gönderilmemiş sayılır.
def decision_annotations(decision):
    row = dict(state=decision.state, phase=decision.phase, decision=decision.decision)
    annotations = {key: value for key, value in row.items() if (value != "")}
    return annotations


# Picture'dan angajman kanallarının değerleri. Radar konisi ve hedef takibi düşman görünmese de yazılır.
def engagement_annotations(picture, radar_range_nm=None):
    if (picture.own is None):
        return {}
    row = dict(enemy_radar_tracked=bool(getattr(picture, "enemy_tracked", False)))
    if picture.profile is not None:
        r_nm = float(radar_range_nm) if radar_range_nm is not None else float(picture.profile.radar_range_nm)
        row["radar_range_nm"] = r_nm
        row["radar_gimbal_deg"] = float(picture.profile.radar_gimbal_deg)
    if (picture.has_enemy):
        own, enemy = picture.own, (picture.enemy_estimated or picture.enemy)
        try:
            row.update(wez_min_range_nm=engagement.AIM120C_MIN_RANGE_NM,
                       wez_max_range_nm=engagement.wez_max_nm(own, enemy),
                       enemy_in_my_wez=engagement.in_wez(own, enemy),
                       me_in_enemy_wez=engagement.in_wez(enemy, own),
                       stern_wez_nm=engagement.r_cold_nm(own),
                       nez_nm=engagement.nez_nm(own, enemy, picture.ata_deg),
                       mar_nm=engagement.mar_nm(own, enemy, picture.ata_deg),
                       dr_nm=engagement.dr_nm(own, enemy),
                       dor_nm=engagement.dor_nm(own, enemy, picture.ata_deg))
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    return {key: value for key, value in row.items() if (isinstance(value, bool) or math.isfinite(value))}


class PilotController(Controller):
    def __init__(self, aircraft_id, pilot, picture, channels=DECISION_CHANNELS, annotate=decision_annotations,
                 kind="python", is_recording=False):
        self.aircraft_ids = (aircraft_id,)
        self.pilot = pilot
        self.picture = picture
        declared = {channel["key"] for channel in channels}
        self.channels = list(channels) + [channel for channel in ENGAGEMENT_CHANNELS if channel["key"] not in declared]
        self.annotate = annotate
        self.kind = kind
        self.is_recording = is_recording

    def start(self, hello, packets):
        self.picture.update(packets[self.aircraft_ids[0]], 0.0)                   # ilk paket: spawn durumu
        info = ControllerInfo(name=type(self.pilot).__name__, kind=self.kind, channels={self.aircraft_ids[0]: self.channels})
        return info

    def decide(self, tick, time_s, packets):
        aircraft_id = self.aircraft_ids[0]
        decision = self.pilot.decide(self.picture)
        flight = {key: value for key, value in decision.command.to_sim(aircraft_id).items() if (key != "id")}
        launch = [dict(target_id=decision.fire_target_id)] if (decision.fire_target_id is not None) else []
        annotations = {}
        if (self.is_recording):                                                 # eğitimde hesaplanmaz (hız)
            annotations = {**engagement_annotations(self.picture), **self.annotate(decision)}
        return {aircraft_id: ControllerOutput(flight=flight, launch=launch, annotations=annotations)}

    def observe(self, tick, time_s, packets):
        self.picture.update(packets[self.aircraft_ids[0]], time_s)
        self.pilot.on_step(self.picture)


def new_picture(scenario, missile_slots=DEFAULT_MISSILE_SLOTS):
    aircraft_types = {aircraft_id: agent["type"] for aircraft_id, agent in scenario["agents"].items()}
    picture = Picture(missile_slots, aircraft_types)
    return picture


# Sim fabrikası: pilot dosyasından kurulan kurallı pilot (file: pilotlar/<ad>.yaml'ın adı ya da bir .yaml yolu).
# seed: pilotun rastgele seçimleri (profil, atış oranı, savunma türü ...); aynı tohum aynı pilot.
def pilot_controller(aircraft_id, scenario, file, seed=0, missile_slots=DEFAULT_MISSILE_SLOTS):
    pilot, _ = pilot_from_file(file, np.random.default_rng(seed))
    controller = PilotController(aircraft_id, pilot, new_picture(scenario, missile_slots), is_recording=True)
    return controller


# Sim fabrikası: görüntüleyiciden (canlı kip) uçurulan operatör. order_source'u sim verir (son emir).
def operator_controller(aircraft_id, scenario, order_source, missile_slots=DEFAULT_MISSILE_SLOTS):
    controller = PilotController(aircraft_id, OperatorPilot(order_source), new_picture(scenario, missile_slots),
                                 kind="operator", is_recording=True)
    return controller
