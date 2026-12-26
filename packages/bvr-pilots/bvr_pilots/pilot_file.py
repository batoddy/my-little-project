"""Pilot dosyası: NormalPilot'un ayarları bir yaml'da (pilotlar/<ad>.yaml), bu modül onu okuyup pilotu kurar.
Dosyada yalnız sayılar ve seçimler durur; profil seçimi, sınavda doktrinin uçuş sırasıyla dönmesi ve rapor açıklaması
burada koddadır. Biçim: pilotlar/README.md.

  load_pilot_file(ad ya da yol)               → ayarlar (dict)
  build_pilot(ayarlar, rng, exam_flight_index) → (NormalPilot, rapor için açıklama)
  pilot_from_file(ad ya da yol, rng, ...)      → ikisi birden
"""
from pathlib import Path

import yaml

from bvr_pilots import engagement
from bvr_pilots.maneuvers import Notch, Out
from bvr_pilots.pilots import NormalPilot, WarningDefense

PILOTS_DIRECTORY = Path(__file__).resolve().parents[1] / "pilotlar"
NO_ESCAPE_FITS = {"AIM120C_KILL_COLD": engagement.AIM120C_KILL_COLD, "AIM120C_R_COLD": engagement.AIM120C_R_COLD}


# Ad verilirse (uzantısız: "pilot_v4.1") pilotlar/<ad>.yaml, yol verilirse o dosya okunur.
def pilot_path(name_or_path):
    path = Path(name_or_path)
    if (path.suffix != ".yaml"):
        path = PILOTS_DIRECTORY / f"{name_or_path}.yaml"
    return path


def load_pilot_file(name_or_path):
    path = pilot_path(name_or_path)
    with path.open(encoding="utf-8") as file:
        spec = yaml.safe_load(file)
    if (spec["type"] != "normal"):
        raise ValueError(f"{path}: bilinmeyen pilot türü {spec['type']!r}; olabilecek: normal")
    return spec


def pilot_from_file(name_or_path, rng, exam_flight_index=None):
    pilot, description = build_pilot(load_pilot_file(name_or_path), rng, exam_flight_index)
    return pilot, description


# Dosyadaki doktrin adları, yazıldığı sırayla (sabit hedef sınavı ilk atışın doktrinini bu adlarla verir).
def doctrine_names(spec):
    names = list(spec["fire"]["doctrines"].keys())
    return names


# exam_flight_index: sınav uçuşunun sırası (eğitimde None); profilleri ve doktrinleri sınavda eşit ölçmek için.
def build_pilot(spec, rng, exam_flight_index=None):
    if ("doctrines" in spec["fire"]):
        pilot, profile = build_doctrine_pilot(spec, rng, exam_flight_index)
    else:
        pilot, profile = build_band_pilot(spec, rng, exam_flight_index)
    description = pilot_description(spec, pilot, profile)
    return pilot, description


# Doktrinli pilot (v3, v4, v4.1): her atışta doktrinlerden biri. Profil varsa uçuş başında seçilir, doktrinleri daraltır.
# Profil eğitimde payına göre rastgele; sınavda ilk atışın doktrini uçuş sırasıyla döner, profil ondan çıkar.
def build_doctrine_pilot(spec, rng, exam_flight_index):
    fire = spec["fire"]
    all_doctrines = tuple((name, tuple(band)) for name, band in fire["doctrines"].items())
    profiles = spec.get("profiles")
    profile = None
    press_share = spec["press_share"]
    doctrines = all_doctrines
    first_doctrine_index = exam_flight_index
    if (profiles is not None):
        first_doctrine = None
        if (exam_flight_index is None):
            profile = draw_profile(profiles, rng)
        else:
            first_doctrine = all_doctrines[exam_flight_index % len(all_doctrines)][0]
            profile = next(name for name, setting in profiles.items() if (first_doctrine in setting["doctrines"]))
        press_share = profiles[profile]["press_share"]
        doctrines = tuple(doctrine for doctrine in all_doctrines if (doctrine[0] in profiles[profile]["doctrines"]))
        first_doctrine_index = None
        if (first_doctrine is not None):
            first_doctrine_index = [name for name, _ in doctrines].index(first_doctrine)
    defense = spec["defense"]
    pilot = NormalPilot(rng, doctrines[0][1], band_or_none(defense["time_band_s"]), defense["notch_share"], press_share,
                        out_share=defense["out_share"], double_shot=fire["double_shot"], mar_nm=fire["mar_nm"],
                        fire_ata_limit_deg=fire["ata_limit_deg"], abort_on_winchester=spec["abort_on_winchester"],
                        doctrines=doctrines, first_doctrine_index=first_doctrine_index,
                        warning_defense=warning_defense(defense["warning"]),
                        hold_fire_on_cold=fire["hold_fire_on_cold"], reserve_last_missile=fire["reserve_last_missile"],
                        no_escape_fit=NO_ESCAPE_FITS[fire["no_escape_fit"]])
    return pilot, profile


# Bantlı pilot (v2 ve eğitimin ilk aşamaları): atış her zaman Rmax'ın bir oranında. Profil varsa atış bandını ve baskı
# payını seçer; profil her uçuşta çekilir (sınavda da: v2'nin tohum uyumu), sınavda üstüne uçuş sırasıyla döner.
def build_band_pilot(spec, rng, exam_flight_index):
    fire = spec["fire"]
    profiles = spec.get("profiles")
    profile = None
    fire_band = band_or_none(fire.get("band"))
    press_share = spec["press_share"]
    if (profiles is not None):
        profile = draw_profile(profiles, rng)
        if (exam_flight_index is not None):
            profile = list(profiles.keys())[exam_flight_index % len(profiles)]
        fire_band = tuple(profiles[profile]["band"])
        press_share = profiles[profile]["press_share"]
    defense = spec["defense"]
    pilot = NormalPilot(rng, fire_band, band_or_none(defense["time_band_s"]), defense["notch_share"], press_share,
                        out_share=defense["out_share"], double_shot=fire["double_shot"], mar_nm=fire["mar_nm"],
                        fire_ata_limit_deg=fire["ata_limit_deg"], abort_on_winchester=spec["abort_on_winchester"],
                        warning_defense=warning_defense(defense["warning"]),
                        hold_fire_on_cold=fire["hold_fire_on_cold"], reserve_last_missile=fire["reserve_last_missile"],
                        no_escape_fit=NO_ESCAPE_FITS[fire["no_escape_fit"]])
    return pilot, profile


# Profil, paylarına göre (dosyadaki sırayla birikimli); tek profilse çekiliş yok.
def draw_profile(profiles, rng):
    names = list(profiles.keys())
    if (len(names) == 1):
        return names[0]
    draw = rng.random()
    total = 0.0
    for name in names:
        total = total + profiles[name]["share"]
        if (draw < total):
            return name
    return names[-1]


def warning_defense(setting):
    if (setting is None):
        return None
    return WarningDefense(maw_share=setting["maw_share"], mlw_delay_band_s=tuple(setting["mlw_delay_band_s"]),
                          maw_delay_band_s=tuple(setting["maw_delay_band_s"]))


def band_or_none(band):
    if (band is None):
        return None
    return tuple(band)


# Rapor ve kayıt dosya adı için: "wez ×0.72, notch, baskıcı" ya da "Rmax ×0.45, drag 14 s, sabırlı"; label varsa sonda.
def pilot_description(spec, pilot, profile):
    defense_name = "notch" if isinstance(pilot.defense, Notch) else ("out" if isinstance(pilot.defense, Out) else "drag")
    if (spec["defense"]["time_band_s"] is not None):
        defense_name = f"{defense_name} {pilot.defense_time_s:.0f} s"
    if ("doctrines" in spec["fire"]):
        description = f"{pilot.doctrine} ×{pilot.fire_fraction:.2f}, {defense_name}"
    else:
        description = f"Rmax ×{pilot.fire_fraction:.2f}, {defense_name}"
    if (profile is not None and len(spec["profiles"]) > 1):
        description = f"{description}, {profile}"
    if (spec.get("label")):
        description = f"{description}, {spec['label']}"
    return description
