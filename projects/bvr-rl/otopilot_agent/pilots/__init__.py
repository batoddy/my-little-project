"""Sensör-yerel taktik pilotlar (Katman-1 IOSM çapaları ve sınav profilleri)."""
from otopilot_agent.pilots.sensor_tactical import (
    ALL_SENSOR_PILOT_PROFILES,
    EXAM_SENSOR_PILOT_NAMES,
    PROBE_SENSOR_PILOT_NAMES,
    TRAIN_SENSOR_PILOT_NAMES,
    SensorDoctrine,
    SensorTacticalController,
    SensorTacticalPilot,
    arena_geometry_nm,
    make_sensor_pilot_controller,
)

__all__ = [
    "ALL_SENSOR_PILOT_PROFILES",
    "EXAM_SENSOR_PILOT_NAMES",
    "PROBE_SENSOR_PILOT_NAMES",
    "TRAIN_SENSOR_PILOT_NAMES",
    "SensorDoctrine",
    "SensorTacticalController",
    "SensorTacticalPilot",
    "arena_geometry_nm",
    "make_sensor_pilot_controller",
]
