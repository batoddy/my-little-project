"""Eski CSV kayıtlarını kayıt spesifikasyonu v1'e çevirir. Kaynak klasöre dokunmaz.

  python BVR-Viewer/kayit_donustur.py <eski kayıt ya da kayıt kökü> <hedef kök>

Kaynak bir kayıt klasörüyse tek kayıt, değilse altındaki bütün kayıtlar (klasör yapısı korunarak) çevrilir.
Eski biçim:  "<model> (<ad>--<uçak>[--<slot>]) [<Takım>].csv" nesne dosyaları, calculations.csv (bütün uçaklar tek dosyada)
v1:          objects/<id>.csv, annotations/<uçak>.csv, nesne ve kanal bilgisi manifest'te
v1 ölçüm sütunlarına sahip nesne dosyaları ve olaylar aynen taşınır. Daha eski ölçüm sütunları v1 birimlerine çevrilir.
"""
import csv
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

from bvr_protocol import recording as spec
from bvr_protocol.channels import GROUP_DECISION, GROUP_ENGAGEMENT, GROUP_GEOMETRY, GROUP_THREAT, infer_channel

# Eski (protokol v2 dönemi) C++ kayıtlarının calculations.csv anahtarları ve kanal türleri. Bugün C++ bunları hello_ack'te kendisi bildirir.
CPP_V2_CHANNELS = (
    dict(key="target_id", type="text", label="Hedef", group=GROUP_DECISION),
    dict(key="state", type="text", label="Durum", group=GROUP_DECISION),
    dict(key="phase", type="text", label="Manevra", group=GROUP_DECISION),
    dict(key="decision", type="text", label="Karar", group=GROUP_DECISION),
    dict(key="range_2d_nm", type="number", unit="NM", label="Menzil (yatay)", group=GROUP_ENGAGEMENT),
    dict(key="range_3d_nm", type="number", unit="NM", label="Menzil", group=GROUP_ENGAGEMENT),
    dict(key="ata_deg", type="number", unit="deg", label="ATA", group=GROUP_ENGAGEMENT),
    dict(key="aspect_deg", type="number", unit="deg", label="Aspect", group=GROUP_ENGAGEMENT),
    dict(key="bearing_deg", type="number", unit="deg", label="Kerteriz", group=GROUP_ENGAGEMENT),
    dict(key="rate_of_closure_kt", type="number", unit="kt", label="Yaklaşma hızı", group=GROUP_ENGAGEMENT),
    dict(key="enemy_closing_kt", type="number", unit="kt", label="Düşmanın yaklaşma hızı", group=GROUP_ENGAGEMENT),
    dict(key="los_north_nm", type="number", unit="NM", label="Görüş hattı kuzey", group=GROUP_ENGAGEMENT),
    dict(key="los_east_nm", type="number", unit="NM", label="Görüş hattı doğu", group=GROUP_ENGAGEMENT),
    dict(key="los_down_nm", type="number", unit="NM", label="Görüş hattı aşağı", group=GROUP_ENGAGEMENT),
    dict(key="a_pole_nm", type="number", unit="NM", label="A-pole", group=GROUP_ENGAGEMENT),
    dict(key="f_pole_nm", type="number", unit="NM", label="F-pole", group=GROUP_ENGAGEMENT),
    dict(key="wez_min_range_nm", type="number", unit="NM", label="WEZ en az", group=GROUP_ENGAGEMENT),
    dict(key="enemy_in_my_wez", type="flag", label="Düşman WEZ'imde", group=GROUP_ENGAGEMENT),
    dict(key="me_in_enemy_wez", type="flag", label="Ben düşman WEZ'inde", group=GROUP_ENGAGEMENT),
    dict(key="wez_max_range_nm", type="ring", unit="NM", center="self", style="wez", label="WEZ", group=GROUP_GEOMETRY),
    dict(key="stern_wez_nm", type="ring", unit="NM", center="target", style="stern_wez", label="Stern WEZ", group=GROUP_GEOMETRY),
    dict(key="nez_nm", type="ring", unit="NM", center="target", style="nez", label="NEZ", group=GROUP_GEOMETRY),
    dict(key="mar_nm", type="ring", unit="NM", center="target", style="mar", label="MAR", group=GROUP_GEOMETRY),
    dict(key="dr_nm", type="ring", unit="NM", center="target", style="dr", label="DR", group=GROUP_GEOMETRY),
    dict(key="dor_nm", type="ring", unit="NM", center="target", style="dor", label="DOR", group=GROUP_GEOMETRY),
    dict(key="tr_nm", type="ring", unit="NM", center="target", style="tr", label="TR", group=GROUP_GEOMETRY),
    dict(key="msr_nm", type="ring", unit="NM", center="target", style="msr", label="MSR", group=GROUP_GEOMETRY),
    dict(key="radar_range_nm", type="number", unit="NM", label="Radar menzili", group=GROUP_GEOMETRY),
    dict(key="radar_gimbal_deg", type="number", unit="deg", label="Radar yarım açısı", group=GROUP_GEOMETRY),
    dict(key="radar", type="cone", center="self", range_key="radar_range_nm", half_angle_key="radar_gimbal_deg",
         label="Radar", group=GROUP_GEOMETRY),
    dict(key="threat_range_nm", type="number", unit="NM", label="Tehdit füzesi menzili", group=GROUP_THREAT),
    dict(key="threat_mach", type="number", label="Tehdit füzesi Mach", group=GROUP_THREAT),
    dict(key="threat_pitbull", type="flag", label="Tehdit pitbull", group=GROUP_THREAT),
    dict(key="pitbull_missile_slots", type="json", label="Pitbull füze slotları", group=GROUP_THREAT),
)
CPP_V2_CONTROLLER = dict(name="otopilot (C++ FSM)", kind="cpp")

KNOWN_CHANNELS = {channel["key"]: channel for channel in CPP_V2_CHANNELS}
OLD_CALCULATIONS = "calculations.csv"
OLD_FILE_NAME = re.compile(r"(?P<model>.+?) \((?P<callsign>[^()]*)\) \[(?P<team>[^\[\]]+)\]")
TACVIEW_FILE_NAME = re.compile(r"(.+?)(?: \(([^()]*)\))?(?: \[([^\[\]]+)\])?")
OLD_RL_CONTROLLER = dict(name="RL ortamı (eski kayıt: pilot bilinmiyor)", kind="python")
OWN_POSITION = {"time_s", "lon_deg", "lat_deg"}
TACVIEW_POSITION = {"Time", "Longitude", "Latitude", "Altitude"}
WGS84_COORDINATES = dict(latitude_reference="WGS84 geodetic", longitude_reference="WGS84",
                         altitude_reference="WGS84 ellipsoid height")


def legacy_object_files(directory):
    if (directory.name in (spec.OBJECTS_DIRECTORY, spec.ANNOTATIONS_DIRECTORY)
            and (directory.parent / spec.MANIFEST_FILE).is_file()):
        return []
    files = []
    for path in sorted(directory.glob("*.csv")):
        if not path.is_file() or path.name == OLD_CALCULATIONS:
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                fields = set(next(csv.reader(handle), ()))
        except (UnicodeError, csv.Error):
            continue
        if TACVIEW_POSITION <= fields or (OWN_POSITION <= fields and fields & {"alt_ft", "alt_m"}):
            files.append(path)
    return files


def is_old_recording(directory):
    manifest_path = directory / spec.MANIFEST_FILE
    if (manifest_path.is_file()):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(manifest, dict) and manifest.get("format") != spec.FORMAT and any(directory.glob("*.csv"))
    return bool(legacy_object_files(directory))


# source_root altındaki eski kayıtları target_root altına aynı göreli yolla çevirir. Dönüş: çevrilen kayıt sayısı.
def convert_tree(source_root, target_root):
    source_root, target_root = Path(source_root), Path(target_root)
    directories = [source_root]
    if not is_old_recording(source_root):
        candidates = {path.parent for path in source_root.rglob(spec.MANIFEST_FILE)}
        candidates.update(path.parent for path in source_root.rglob("*.csv") if path.parent.name not in
                          (spec.OBJECTS_DIRECTORY, spec.ANNOTATIONS_DIRECTORY))
        directories = sorted(path for path in candidates if is_old_recording(path))
    destinations = [(directory, target_root / (directory.name if directory == source_root else directory.relative_to(source_root)))
                    for directory in directories]
    if destinations:
        _convert_batch(destinations, target_root)
    return len(directories)


def convert_recording(source, target):
    _convert_batch([(source, target)], target.parent)
    return target


def _convert_batch(destinations, staging_root):
    staging_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging_root, prefix=".donusum-") as temporary:
        completed = []
        for source, target in destinations:
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Hedef zaten var: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(temporary) / str(len(completed))
            _write_recording(source, staged)
            completed.append((staged, target))
        published = []
        try:
            for staged, target in completed:
                if target.exists() or target.is_symlink():
                    raise FileExistsError(f"Hedef zaten var: {target}")
                staged.rename(target)
                published.append((staged, target))
        except OSError:
            for staged, target in reversed(published):
                target.rename(staged)
            raise


def _write_recording(source, target):
    manifest_path = source / spec.MANIFEST_FILE
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if not manifest_path.is_file():
        old_manifest["coordinates"] = WGS84_COORDINATES
    scenario = old_manifest.get("scenario") or {}
    target.mkdir(parents=True)
    (target / spec.OBJECTS_DIRECTORY).mkdir()
    (target / spec.ANNOTATIONS_DIRECTORY).mkdir()
    objects = [convert_object(source, target, entry, scenario) for entry in old_objects(source, old_manifest)]
    events_path = source / spec.EVENTS_FILE
    (target / spec.EVENTS_FILE).write_bytes(events_path.read_bytes() if (events_path.is_file()) else b"")
    aircraft_ids = [entry["id"] for entry in objects if (entry["kind"] == "aircraft")]
    is_cpp = ("C++" in str((old_manifest.get("calculations") or {}).get("source", "C++")))
    annotations = convert_calculations(source, target, aircraft_ids, is_cpp)
    controller = CPP_V2_CONTROLLER if (is_cpp) else OLD_RL_CONTROLLER
    manifest = dict(
        format=spec.FORMAT, format_version=spec.FORMAT_VERSION, protocol="2" if (is_cpp) else None,
        producer=dict(name="kayit_donustur", version="1", source_schema_version=old_manifest.get("schema_version")),
        created_at=old_manifest.get("created_at", ""), snapshots=old_manifest.get("snapshots", 0),
        events=old_manifest.get("events", 0), coordinates=old_manifest["coordinates"],
        conversions=old_manifest.get("conversions", ""), columns=old_manifest.get("columns", {}),
        simulation=old_manifest.get("simulation", {}), scenario=old_manifest.get("scenario"),
        live=old_manifest.get("live"), objects=objects,
        controllers={aircraft_id: dict(controller) for aircraft_id in aircraft_ids},
        annotations=annotations, files=dict(events=spec.EVENTS_FILE))
    (target / spec.MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


# Eski manifest'in objects listesi; yoksa (çok eski kayıt) dosya adından.
def old_objects(source, old_manifest):
    entries = old_manifest.get("objects")
    if (not entries):
        entries = [object_from_file_name(path) for path in legacy_object_files(source)]
    return entries


def object_from_file_name(path):
    match = OLD_FILE_NAME.fullmatch(path.stem)
    model, callsign, team = match.groups() if match else TACVIEW_FILE_NAME.fullmatch(path.stem).groups()
    parts = (callsign or model).split("--")
    if len(parts) == 1:
        return dict(file=path.name, kind="aircraft", key=path.stem, name=parts[0], team=team or "", model=model)
    is_missile = (len(parts) > 2)
    entry = dict(file=path.name, kind="missile" if (is_missile) else "aircraft", key=parts[1], name=parts[0],
                 team=team or "", model=model)
    if (is_missile):
        entry.update(carrier=parts[1], ammo_id=int(parts[2]))
    return entry


# v1 sütunlarını korur, eski ölçüm sütunlarını v1 birimlerine dönüştürür.
def convert_object(source, target, entry, scenario):
    agents = scenario.get("agents") or {}
    if (entry["kind"] == "aircraft"):
        object_id = entry["key"]
        result = dict(id=object_id, kind="aircraft", name=entry["name"], team=entry["team"],
                      type=(agents.get(object_id) or {}).get("type", "F16"), model=entry["model"],
                      model_hint=model_hint(entry["model"]))
        if ("ammo" in entry):
            result["ammo"] = entry["ammo"]
    else:
        carrier, slot = entry["carrier"], int(entry["ammo_id"])
        object_id = f"{carrier}/missile/{slot}"
        result = dict(id=object_id, kind="missile", name=f"{entry['name']}-{slot}", team=entry["team"],
                      type=missile_profile(agents.get(carrier) or {}, slot), model=entry["model"],
                      model_hint=model_hint(entry["model"]), carrier=carrier, slot=slot)
    file_name = spec.object_file(object_id)
    columns = copy_object_csv(source / entry["file"], target / file_name)
    result.update(file=file_name, columns=columns)
    return result


LEGACY_COLUMNS = {
    "Time": ("time_s", 1), "Longitude": ("lon_deg", 1), "Latitude": ("lat_deg", 1),
    "Altitude": ("alt_ft", 1 / 0.3048), "alt_m": ("alt_ft", 1 / 0.3048),
    "Roll (deg)": ("roll_deg", 1), "Pitch (deg)": ("pitch_deg", 1), "Yaw (deg)": ("yaw_deg", 1),
    "TAS": ("tas_kt", 3600 / 1852), "Mach": ("mach", 1), "velocities/mach": ("mach", 1),
    "forces/load-factor": ("load_factor_g", 1),
    **{key: (column, 0.3048 * 3600 / 1852) for key, column in (
        ("tas_fps", "tas_kt"), ("velocities/vt-fps", "tas_kt"),
        ("vel_north_fps", "vel_north_kt"), ("velocities/v-north-fps", "vel_north_kt"),
        ("vel_east_fps", "vel_east_kt"), ("velocities/v-east-fps", "vel_east_kt"),
        ("vel_down_fps", "vel_down_kt"), ("velocities/v-down-fps", "vel_down_kt"))},
}


def copy_object_csv(source, target):
    with source.open(encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        columns = reader.fieldnames or []
        if not LEGACY_COLUMNS.keys() & set(columns):
            with source.open("rb") as binary, target.open("xb") as outfile:
                shutil.copyfileobj(binary, outfile)
            return columns
        output_columns = {column: (column, 1) for column in columns if column not in LEGACY_COLUMNS}
        for old, (new, factor) in LEGACY_COLUMNS.items():
            if old in columns:
                output_columns.setdefault(new, (old, factor))
        with target.open("x", encoding="utf-8", newline="") as outfile:
            writer = csv.DictWriter(outfile, fieldnames=list(output_columns))
            writer.writeheader()
            altitude = None
            for row in reader:
                if None in row:
                    raise ValueError(f"{source.name}, satır {reader.line_num}: sütun sayısı uyuşmuyor")
                converted = {new: float(row[old]) * factor if row[old] and factor != 1 else row[old]
                             for new, (old, factor) in output_columns.items()}
                if "Latitude" in row:
                    if row["Altitude"]:
                        altitude = float(row["Altitude"])
                    if row["Latitude"] and altitude is not None:
                        converted["lat_deg"] = geodetic_latitude(float(row["Latitude"]), altitude)
                writer.writerow(converted)
    return list(output_columns)


def geodetic_latitude(latitude, altitude):
    lat = math.radians(latitude)
    a, b = 6378137.0, 6356752.314245
    radius = 1 / math.hypot(math.cos(lat) / a, math.sin(lat) / b) + altitude
    x, z = radius * math.cos(lat), radius * math.sin(lat)
    e2 = 6.69437999014e-3
    phi = math.atan2(z, (1 - e2) * x)
    for _ in range(8):
        n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
        phi = math.atan2(z + e2 * n * math.sin(phi), x)
    return math.degrees(phi)


def model_hint(model):
    upper = model.upper()
    hint = ("f16" if (re.match(r"^F[- ]?16", upper)) else "aim120" if (upper.startswith(("AIM-120", "AMRAAM")))
            else "generic")
    return hint


# Senaryodaki ammo sırasından slotun füze profili (sim slotları bu sırayla dizer).
def missile_profile(agent, slot):
    profiles = [profile for profile, count in (agent.get("ammo") or {}).items() for _ in range(int(count))]
    profile = profiles[slot] if (slot < len(profiles)) else "bilinmiyor"
    return profile


# calculations.csv'yi uçak başına annotations/<uçak>.csv'ye böler. Hücreler aynen taşınır.
def convert_calculations(source, target, aircraft_ids, is_cpp):
    path = source / OLD_CALCULATIONS
    annotations = {}
    if (path.is_file()):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            keys = [key for key in (reader.fieldnames or []) if (key not in ("time_s", "id"))]
            rows = list(reader)
        for aircraft_id in aircraft_ids:
            aircraft_rows = [rename_probability_columns(row) for row in rows if (row["id"] == aircraft_id)]
            channels = declared_channels(keys, aircraft_rows, is_cpp)
            columns = [spec.TIME_COLUMN] + [column for channel in channels for column in spec.channel_columns(channel)]
            file_name = spec.annotation_file(aircraft_id)
            with (target / file_name).open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(aircraft_rows)
            annotations[aircraft_id] = dict(file=file_name, rows=len(aircraft_rows), channels=channels)
    return annotations


# Eski RL kaydı: agent_prob_<manevra> sütunları v1'de tek distribution kanalının agent_prob.<manevra> sütunlarıdır.
OLD_PROBABILITY_PREFIX = "agent_prob_"
PROBABILITY_KEY = "agent_prob"


def rename_probability_columns(row):
    renamed = {(PROBABILITY_KEY + "." + key[len(OLD_PROBABILITY_PREFIX):] if (key.startswith(OLD_PROBABILITY_PREFIX)) else key): value
               for key, value in row.items()}
    return renamed


# C++ kaydı: CPP_V2_CHANNELS sırası, ardından bilinmeyen anahtarlar. RL kaydı: sütun sırası; manevra olasılıkları tek dağılım kanalı.
def declared_channels(keys, rows, is_cpp):
    channels = [dict(channel) for channel in CPP_V2_CHANNELS] if (is_cpp) else []
    declared = {channel["key"] for channel in channels}
    options = [key[len(OLD_PROBABILITY_PREFIX):] for key in keys if (key.startswith(OLD_PROBABILITY_PREFIX))]
    for key in keys:
        if (key.startswith(OLD_PROBABILITY_PREFIX) and PROBABILITY_KEY not in declared):
            channels.append(dict(key=PROBABILITY_KEY, type="distribution", options=options, label="Manevra olasılıkları",
                                 group="olasılık"))
            declared.add(PROBABILITY_KEY)
        elif (not key.startswith(OLD_PROBABILITY_PREFIX) and key not in declared):
            channels.append(infer_channel(key, [row[key] for row in rows], KNOWN_CHANNELS))
    return channels


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if (len(sys.argv) != 3):
        sys.exit(__doc__)
    count = convert_tree(sys.argv[1], sys.argv[2])
    print(f"{count} kayıt çevrildi → {sys.argv[2]}")
