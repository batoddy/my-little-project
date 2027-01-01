"""Parametre dosyalarını okuma. Değerlerin kaynakları dosyaların içinde yorum olarak durur."""
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import yaml

DATA_DIRECTORY = Path(__file__).resolve().parent


@dataclass(frozen=True)
class MissileProfile:
    name: str                 # görünen ad (kayıt dosyası)
    designation: str          # C++ profil tablosundaki ad
    profile: str              # dosya adı (data/missiles/<profile>.yaml); yükleyici doldurur
    mass_launch_kg: float
    propellant_kg: float
    thrust_n: float
    burn_s: float
    diameter_m: float
    drag_coeff_base: float
    plume_drag_factor: float
    max_g: float
    min_guide_mach: float
    self_destruct_s: float
    arming_s: float
    pitbull_nm: float
    seeker_field_deg: float
    seeker_range_nm: float
    navigation_constant: float
    fuze_radius_m: float
    sustain_thrust_n: float = 0.0     # ikinci kademe (yoksa 0)
    sustain_s: float = 0.0
    lift_g_per_kpa: float = 0.0       # kaldırma sınırlı azami G: g = bu × dinamik basınç (kPa); 0 = kapalı (yalnız max_g)


@dataclass(frozen=True)
class AircraftProfile:
    name: str                 # görünen ad (kayıt)
    jsbsim_model: str         # JSBSim model adı: <jsbsim_root>/aircraft/<ad>/<ad>.xml
    g_min: float              # doğrudan modda kabul edilen en küçük yük
    g_max: float              # kabul edilen en büyük yük (g ve g_limit)
    rcs_m2: float
    radar: dict               # sensors/radar.py alanları
    model_hint: str = "generic"   # görüntüleyicinin 3B modeli
    jsbsim_root: str = None   # aircraft/ ve engine/ klasörlerinin üstü; None: paketin jsbsim_data'sı; göreli yol .yaml'a göre
    control: dict = field(default_factory=dict)   # flight_control/parameters.py'de ezilecek sabitler


# Koddan tanımlanan profiller (define_missile / define_aircraft): ad → profil. Dosyalardan önce bakılır.
_defined_missiles = {}
_defined_aircraft = {}


def load_missile(name="aim120c5"):
    """Füze profili: koddan tanımlanmış ad, data/missiles/<name>.yaml ya da .yaml dosya yolu → MissileProfile."""
    if name in _defined_missiles:
        return _defined_missiles[name]
    path = _profile_path("missiles", name, _defined_missiles)
    return MissileProfile(**dict(_read_profile(path, MissileProfile), profile=path.stem))


def load_aircraft(name="f16"):
    """Uçak profili: koddan tanımlanmış ad, data/aircraft/<name>.yaml ya da .yaml dosya yolu → AircraftProfile.
    Bilinmeyen ad hata verir: sessizce başka uçak uçurulmaz."""
    if name in _defined_aircraft:
        return _defined_aircraft[name]
    path = _profile_path("aircraft", name, _defined_aircraft)
    values = _read_profile(path, AircraftProfile)
    if values.get("jsbsim_root"):
        values["jsbsim_root"] = str((path.parent / values["jsbsim_root"]).resolve())
    return AircraftProfile(**values)


def define_missile(name, base="aim120c5", **changes):
    """Koddan füze profili: base'in kopyası, verilen alanlar değişir. Sonra adıyla kullanılır (ammo, add_missile)."""
    _defined_missiles[name] = replace(load_missile(base), **dict(changes, profile=name))


def define_aircraft(name, base="f16", **changes):
    """Koddan uçak profili: base'in kopyası, verilen alanlar değişir. Sonra adıyla kullanılır (model=...).
    jsbsim_model değişiyorsa otopilot ayarı da yapılmalı: control=dict(K_PHI=..., KP_G=..., ...)."""
    _defined_aircraft[name] = replace(load_aircraft(base), **changes)


def _profile_path(folder, name, defined):
    if str(name).lower().endswith((".yaml", ".yml")):
        path = Path(name).resolve()
        if not path.is_file():
            raise ValueError(f"Profil dosyası yok: {path}")
        return path
    known = {path.stem: path for path in (DATA_DIRECTORY / folder).glob("*.yaml")}
    if name not in known:
        raise ValueError(f"Bilinmeyen profil {name!r} ({folder}). Tanımlı olanlar: {sorted([*known, *defined])}; "
                         "kendi profilin için .yaml yolu da verebilirsin.")
    return known[name]


def _read_profile(path, profile_class):
    """Profil dosyası → sözlük. Bilinmeyen alan hata verir."""
    with path.open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    unknown = set(values) - {item.name for item in fields(profile_class)}
    if unknown:
        raise ValueError(f"{path.name}: bilinmeyen alanlar {sorted(unknown)}")
    return values
