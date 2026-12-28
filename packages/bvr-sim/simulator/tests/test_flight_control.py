"""Uçuş kontrolü: geometri, manevra düzlemi işaretleri, yatış hızı komutu ve kısa bir dönüş.

Çalıştırma (depo kökünden): python -m pytest packages/bvr-sim/simulator/tests -q
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # packages/bvr-sim/

from simulator.flight_control import parameters as P
from simulator.flight_control.aml import (desired_direction, desired_gamma, lift_command, roll_rate_command)
from simulator.flight_control.geometry import bank_angle, body_axes, direction, wrap_pi
from simulator.simulation import Simulation

NORTH = np.array([1.0, 0.0, 0.0])
EAST = np.array([0.0, 1.0, 0.0])
SPEED = 270.0                                    # m/s, ~M0.9 10 km


def bank_deg(lift, v_hat=NORTH):
    return math.degrees(bank_angle(lift, v_hat, EAST))


class GeometryTest(unittest.TestCase):
    def test_wrap(self):
        self.assertAlmostEqual(wrap_pi(math.radians(190)), math.radians(-170))
        self.assertAlmostEqual(wrap_pi(math.radians(-190)), math.radians(170))

    def test_direction(self):
        np.testing.assert_allclose(direction(math.radians(90), 0.0), EAST, atol=1e-12)
        self.assertAlmostEqual(direction(0.0, math.radians(30))[2], -0.5)          # tırmanış: aşağı bileşen negatif

    def test_body_axes_level_north(self):
        x, y, z = body_axes(0.0, 0.0, 0.0)
        np.testing.assert_allclose(np.vstack((x, y, z)), np.eye(3), atol=1e-12)

    def test_body_axes_orthonormal(self):
        axes = np.vstack(body_axes(0.4, -0.3, 2.0))
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)

    def test_bank_angle_matches_roll(self):
        for roll in (-120.0, -30.0, 0.0, 45.0, 170.0):
            _, _, z = body_axes(math.radians(roll), 0.0, 0.0)
            self.assertAlmostEqual(bank_deg(-np.array(z)), roll, places=9)                   # kaldırma −z gövde

    def test_bank_angle_signs(self):
        self.assertAlmostEqual(bank_deg(np.array([0.0, 0.0, -1.0])), 0.0)          # yukarı: düz
        self.assertAlmostEqual(bank_deg(EAST), 90.0)                               # sağa
        self.assertAlmostEqual(bank_deg(-EAST), -90.0)                             # sola


class DesiredDirectionTest(unittest.TestCase):
    def test_lead_clipped(self):
        target = desired_direction(math.radians(180), 0.0, 0.0)                    # 180°: en fazla 90° önde
        self.assertAlmostEqual(abs(target[1]), 1.0, places=9)
        target = desired_direction(math.radians(30), 0.0, 0.0)
        np.testing.assert_allclose(target, direction(math.radians(30), 0.0), atol=1e-12)
        target = desired_direction(math.radians(350), 0.0, 0.0)                    # 350°: sola 10°
        self.assertLess(target[1], 0.0)

    def test_gamma_limits(self):
        self.assertAlmostEqual(desired_gamma(5000.0, SPEED), math.atan2(P.VZ_UP_MAX, SPEED))
        self.assertAlmostEqual(desired_gamma(-5000.0, SPEED), math.atan2(-P.VZ_DOWN_MAX, SPEED))
        self.assertAlmostEqual(desired_gamma(100.0, SPEED), math.atan2(P.K_H * 100.0, SPEED))


class LiftCommandTest(unittest.TestCase):
    def test_level_flight_wings_level_1g(self):
        lift, plane = lift_command(NORTH, SPEED, NORTH, 6.0, EAST)
        self.assertFalse(plane)
        self.assertAlmostEqual(bank_deg(lift), 0.0)
        self.assertAlmostEqual(np.linalg.norm(lift) / P.G0_MPS2, 1.0)

    def test_large_right_turn_maneuver_plane(self):
        lift, plane = lift_command(NORTH, SPEED, EAST, 6.0, EAST)
        self.assertTrue(plane)
        self.assertAlmostEqual(np.linalg.norm(lift) / P.G0_MPS2, 6.0)
        self.assertAlmostEqual(bank_deg(lift), math.degrees(math.acos(1.0 / 6.0)), places=6)   # GRAVITY_COMPENSATION 1: n·cosφ = 1

    def test_large_left_turn_negative_bank(self):
        lift, plane = lift_command(NORTH, SPEED, -EAST, 3.0, EAST)
        self.assertTrue(plane)
        self.assertAlmostEqual(bank_deg(lift), -math.degrees(math.acos(1.0 / 3.0)), places=6)

    def test_small_correction_pointing(self):
        lift, plane = lift_command(NORTH, SPEED, direction(math.radians(2), 0.0), 6.0, EAST)
        self.assertFalse(plane)
        self.assertGreater(bank_deg(lift), 0.0)
        expected = math.degrees(math.atan2(SPEED * P.K_POINT * math.radians(2), P.G0_MPS2))
        self.assertAlmostEqual(bank_deg(lift), expected, places=1)

    def test_descent_never_inverted(self):
        lift, _ = lift_command(NORTH, SPEED, direction(0.0, math.radians(-40)), 6.0, EAST)
        self.assertAlmostEqual(bank_deg(lift), 0.0)
        self.assertAlmostEqual(np.linalg.norm(lift), P.G0_MPS2 - P.A_DOWN_MAX)


class RollRateCommandTest(unittest.TestCase):
    QBAR = 15000.0                                # Pa, 10 km M0.9

    def test_linear_region(self):
        error = math.radians(2.0)
        self.assertAlmostEqual(roll_rate_command(error, self.QBAR), P.K_PHI * error)
        self.assertAlmostEqual(roll_rate_command(-error, self.QBAR), -P.K_PHI * error)

    def test_rate_limit(self):
        self.assertAlmostEqual(roll_rate_command(math.radians(170), 1e6), math.radians(P.P_MAX_DPS))

    def test_bang_bang_region(self):
        error = math.radians(90.0)
        pdot = math.radians(P.PDOT_PER_QBAR * 2000.0 / 1000.0)                    # düşük q̄: ivme sınırı baskın
        self.assertAlmostEqual(roll_rate_command(error, 2000.0), math.sqrt(2.0 * pdot * error))


class TurnScenarioTest(unittest.TestCase):
    def test_turn_30_deg(self):
        agent = dict(name="T", type="F16", team="Blue", ammo={}, throttle=0.6,
                     spawn=dict(lat=59.0, long=18.0, alt=8000.0, vel=260.0, heading=0.0))
        simulation = Simulation(dict(world=dict(duration_s=30.0, sleep_s=0.0, physics_steps_per_tick=10),
                                     agents=dict(blue=agent)))
        model = simulation.aircraft["blue"].model
        command = [dict(id="blue", heading_deg=30.0, altitude_m=8000.0, throttle=0.6, g_limit=4.0)]
        for _ in range(12 * 20):                                                  # 20 s
            simulation.step(command)
        _, track = model.flight_path_deg
        self.assertLess(abs(track - 30.0), 1.0)
        self.assertLess(abs(model.alt_m - 8000.0), 50.0)
        self.assertLess(abs(model.roll_deg), 5.0)


class FakeModel:
    """AML'nin okuduğu değerleri veren, yazdığı kumandayı tutan model. Türetmeler JSBSimModel'in property'leriyle aynı."""

    def __init__(self, state):
        self.state = state                               # control_state() düzeni
        self.controls = None

    def control_state(self):
        return self.state

    velocity_ned_mps = property(lambda self: list(self.state[0:3]))
    roll_deg = property(lambda self: self.state[3])
    pitch_deg = property(lambda self: self.state[4])
    yaw_deg = property(lambda self: self.state[5])
    alt_m = property(lambda self: self.state[6])
    load_factor = property(lambda self: self.state[7])
    qbar_pa = property(lambda self: self.state[8])
    body_rates_dps = property(lambda self: [self.state[9], 0.0, 0.0])

    @property
    def flight_path_deg(self):
        north, east, down = self.velocity_ned_mps
        return (math.degrees(math.atan2(-down, math.hypot(north, east))),
                math.degrees(math.atan2(east, north)) % 360.0)

    def set_controls(self, aileron, elevator, rudder, throttle):
        self.controls = (aileron, elevator, rudder, throttle)


class HotPathEquivalenceTest(unittest.TestCase):
    """aml.py'nin satır içi hedef yolu (_update_target) başvuru yoluyla (_update_reference) bit düzeyinde aynı kumandayı verir.
    FBW integrali ve doygunluk süresi adımdan adıma taşınır: doygunluk (g_plane) dalı da sınanır."""

    def random_state(self, rng):
        speed = rng.uniform(120.0, 480.0)
        heading, climb = rng.uniform(-math.pi, math.pi), rng.uniform(-0.6, 0.6)
        return (speed * math.cos(climb) * math.cos(heading), speed * math.cos(climb) * math.sin(heading),
                -speed * math.sin(climb), rng.uniform(-180.0, 180.0), rng.uniform(-60.0, 60.0), rng.uniform(0.0, 360.0),
                rng.uniform(500.0, 14000.0), rng.uniform(-1.0, 9.0), rng.uniform(1000.0, 70000.0), rng.uniform(-250.0, 250.0))

    def random_command(self, rng, alt_m):
        from simulator.flight_control import FlightCommand
        g_limit = (None, 1.5, 3.0, 6.0, 9.0)[int(rng.integers(5))]
        return FlightCommand(heading_deg=rng.uniform(-360.0, 360.0), altitude_m=alt_m + rng.uniform(-4000.0, 4000.0),
                             throttle=rng.uniform(0.0, 1.0), g_limit=g_limit)

    def assert_same_sequence(self, states_and_commands):
        from simulator.flight_control.aml import AMLController
        fast, reference = AMLController(), AMLController()
        for index, (state, command) in enumerate(states_and_commands):
            fast_model, reference_model = FakeModel(state), FakeModel(state)
            fast._update_target(command, fast_model)
            reference._update_reference(command, reference_model)
            self.assertEqual(fast_model.controls, reference_model.controls, f"adım {index}: kumanda farklı")
            self.assertEqual((fast.fbw.g_integral, fast.fbw.saturated_s),
                             (reference.fbw.g_integral, reference.fbw.saturated_s), f"adım {index}: FBW durumu farklı")

    def test_random_sequence(self):
        rng = np.random.default_rng(7)
        sequence = []
        for _ in range(3000):
            state = tuple(float(x) for x in self.random_state(rng))
            sequence.append((state, self.random_command(rng, state[6])))
        self.assert_same_sequence(sequence)

    def test_saturation_and_edge_cases(self):
        from simulator.flight_control import FlightCommand
        level = (250.0, 0.0, 0.0, 0.0, 2.0, 0.0, 9000.0, 1.0, 20000.0, 0.0)
        banked = (250.0, 0.0, 0.0, 83.0, 2.0, 0.0, 9000.0, 1.0, 20000.0, 0.0)  # 9 g dönüş yatışında ama yük 1 g'de kalıyor
        hard_turn = FlightCommand(heading_deg=180.0, altitude_m=9000.0, throttle=0.5, g_limit=9.0)
        sequence = [(banked, hard_turn)] * 400                                  # yük ulaşılamıyor: elevator doygun > 1 s
        vertical = (0.0, 0.0, -300.0, 10.0, 80.0, 45.0, 9000.0, 1.0, 20000.0, 5.0)  # V̂ dikey: level_frame yedek yolu
        sequence += [(vertical, hard_turn)] * 3
        sequence += [(level, FlightCommand(heading_deg=0.0, altitude_m=9000.0, throttle=0.5))] * 3   # hedefte, g_limit yok
        self.assert_same_sequence(sequence)


if __name__ == "__main__":
    unittest.main()
