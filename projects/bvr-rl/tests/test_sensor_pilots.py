"""Sensör-yerel taktik pilotlar (Katman-1 IOSM) birim testleri."""
from __future__ import annotations

import math

from otopilot_agent.env.actions import ACTION_COUNT, THROTTLE_COUNT
from otopilot_agent.env.config import SensorSettings
from otopilot_agent.env.scenarios import EXAM_GEOMETRIES_10_SENSOR, build_scenario
from otopilot_agent.pilots.sensor_tactical import (
    ALL_SENSOR_PILOT_PROFILES,
    DRY_THROTTLE_VALUES,
    EXAM_SENSOR_PILOT_NAMES,
    PROBE_SENSOR_PILOT_NAMES,
    TRAIN_SENSOR_PILOT_NAMES,
    arena_geometry_nm,
    make_sensor_pilot_controller,
)
from simulator.session import Session


def test_sensor_pilot_roster_and_no_truth_leak():
    assert len(TRAIN_SENSOR_PILOT_NAMES) == 5
    assert len(EXAM_SENSOR_PILOT_NAMES) == 3
    assert "spam_38nm_skate" in PROBE_SENSOR_PILOT_NAMES
    for name in ALL_SENSOR_PILOT_PROFILES:
        ctrl = make_sensor_pilot_controller("blue", name, seed=1, jitter_pct=0.15)
        assert ctrl.wants_all_packets is False, f"{name} asla tüm paketleri istememeli!"
        assert ctrl.agent_pilot.throttle_values == DRY_THROTTLE_VALUES
        assert math.isclose(ctrl.agent_pilot.throttle_values[-1], 0.45)


def test_arena_geometry_nm_directions():
    # Merkez kuzeyde 30 NM -> kerteriz ~0 deg, marj = 65 - 30 = 35 NM
    d, margin, brg, rel = arena_geometry_nm(59.0, 18.0, 0.0, 59.5, 18.0, 65.0)
    assert math.isclose(d, 30.0, abs_tol=0.2)
    assert math.isclose(margin, 35.0, abs_tol=0.2)
    assert abs(brg) < 1.0
    assert abs(rel) < 1.0


def test_sensor_pilot_runs_cleanly_in_real_sim():
    spec = EXAM_GEOMETRIES_10_SENSOR[0]
    sc = build_scenario(spec, duration_s=40.0, sensors=True, sensor_config=SensorSettings().to_sim_world_dict())
    c_lat = 59.0 + 0.5 * (spec.range_nm / 60.0)
    cb = make_sensor_pilot_controller("blue", "sn_double_tap_press", seed=3, jitter_pct=0.15, arena_center_lat=c_lat, arena_radius_nm=45.0)
    cr = make_sensor_pilot_controller("red", "sn_skate_disciplined", seed=4, jitter_pct=0.15, arena_center_lat=c_lat, arena_radius_nm=45.0)
    sess = Session(sc, {"blue": cb, "red": cr}, recorder=None)
    sess.start()
    for _ in range(120):
        if sess.is_over:
            break
        sess.step()
    sess.finish()
    assert sum(cb.action_counter.values()) >= 5
    assert all(0 <= k < ACTION_COUNT for k in cb.action_counter)
    assert cb.agent_pilot.throttle_index in range(THROTTLE_COUNT)
