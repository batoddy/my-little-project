"""Radar (menzil, görüş alanı, notch), iz dosyası, RWR ve doğrudan mod."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # packages/bvr-sim/

from simulator.scenario import load_scenario
from simulator.simulation import Simulation


def scenario(range_nm, red_heading=180.0, red_alt=10000.0):
    sc = load_scenario()
    sc["world"]["duration_s"] = 60
    sc["world"]["sensors"] = True                     # radar testleri sensörler açıkken
    sc["agents"]["red"]["spawn"].update(lat=59.0 + range_nm / 60.0, heading=red_heading, alt=red_alt)
    return sc


class RadarTest(unittest.TestCase):
    def test_range_formula(self):                     # OPRF apg-68: 70 NM · (2 / 3.2)^(1/4)
        radar = Simulation(scenario(30)).aircraft["blue"].radar
        self.assertAlmostEqual(radar.detection_range_m(2.0) / 1852.0, 70.0 * (2.0 / 3.2) ** 0.25, places=6)

    def test_inside_and_outside_range(self):
        self.assertEqual([c["id"] for c in Simulation(scenario(40)).packet("blue")["contacts"]], ["red"])
        self.assertEqual(Simulation(scenario(70)).packet("blue")["contacts"], [])

    def test_behind_not_seen(self):                   # kırmızı mavinin arkasında (güneyinde)
        sim = Simulation(scenario(-30, red_heading=0.0))
        self.assertEqual(sim.packet("blue")["contacts"], [])

    def test_notch_look_down(self):                   # kırmızı alçakta ve görüş hattına dik (beam) uçuyor
        sim = Simulation(scenario(30, red_heading=90.0, red_alt=5000.0))
        self.assertEqual(sim.packet("blue")["contacts"], [])
        sim = Simulation(scenario(30, red_heading=90.0, red_alt=12000.0))   # yukarı bakış: notch yok
        self.assertEqual([c["id"] for c in sim.packet("blue")["contacts"]], ["red"])

    def test_track_memory_and_rwr(self):
        sim = Simulation(scenario(40))
        self.assertEqual([r["emitter_id"] for r in sim.packet("red")["rwr"]], ["blue"])
        self.assertIn("radar_contact", [e["type"] for e in sim.events["blue"]])
        commands = sim.read_flight_commands()
        commands[0]["heading_deg"] = 180.0             # mavi geri döner: kırmızı arkada kalır
        commands[0]["g_limit"] = 6.0
        for _ in range(12 * 20):
            sim.step(commands)
        contact = sim.packet("blue")["contacts"][0]
        self.assertFalse(contact["tracked"])
        self.assertGreater(contact["age_s"], 0.0)

    def test_rwr_one_way_long_range_and_fov(self):
        # 80 NM: radar görmez (>62.2 NM), ama tek yönlü RWR (110 NM) düşman burnu bize bakıyorsa görür
        sim = Simulation(scenario(80, red_heading=180.0))
        self.assertEqual(sim.packet("blue")["contacts"], [])
        rwr = sim.packet("blue")["rwr"]
        self.assertEqual(len(rwr), 1)
        self.assertEqual(rwr[0]["emitter_id"], "red")
        self.assertLess(min(rwr[0]["bearing_deg"], 360.0 - rwr[0]["bearing_deg"]), 1.0)
        # Düşman 180° arkasını dönerse RWR kesilir
        sim_away = Simulation(scenario(80, red_heading=0.0))
        self.assertEqual(sim_away.packet("blue")["rwr"], [])

    def test_look_down_margin_prevents_2d_false_notch(self):
        sc = scenario(30, red_heading=90.0, red_alt=9850.0)
        sc["world"]["sensor_config"] = {"look_down_margin_m": 300.0, "notch_speed_kt": 15.0}
        self.assertEqual([c["id"] for c in Simulation(sc).packet("blue")["contacts"]], ["red"])
        sc_low = scenario(30, red_heading=90.0, red_alt=9500.0)
        sc_low["world"]["sensor_config"] = {"look_down_margin_m": 300.0, "notch_speed_kt": 15.0}
        self.assertEqual(Simulation(sc_low).packet("blue")["contacts"], [])

    def test_realistic_missile_warnings_boost_midcourse_pitbull(self):
        # 1) 40 NM (> 30 NM boost menzili): atışta ve orta safhada sıfır uyarı, launch event yok
        sc_far = scenario(40)
        sc_far["world"]["sensor_config"] = {"maw_mode": "uv_boost", "maw_boost_range_nm": 30.0}
        sim_far = Simulation(sc_far)
        sim_far.step(sim_far.read_flight_commands(), [dict(id="red", target_id="blue")])
        self.assertEqual(sim_far.packet("blue")["warnings"], [])
        self.assertNotIn("missile_launch_warning", [e["type"] for e in sim_far.packet("blue")["events"]])

        # 2) 25 NM (<= 30 NM boost menzili): motor yanarken yalnız yön (kinematics=None), motor sönünce sessiz!
        sc_mid = scenario(25)
        sc_mid["world"]["sensor_config"] = {"maw_mode": "uv_boost", "maw_boost_range_nm": 30.0}
        sim_mid = Simulation(sc_mid)
        cmds = sim_mid.read_flight_commands()
        sim_mid.step(cmds, [dict(id="red", target_id="blue")])
        w_boost = sim_mid.packet("blue")["warnings"]
        self.assertEqual(len(w_boost), 1)
        self.assertEqual(w_boost[0]["source"], "maw_boost")
        self.assertFalse(w_boost[0]["is_active"])
        self.assertIsNone(w_boost[0]["kinematics"])
        self.assertIsNone(w_boost[0]["flight_time_s"])
        self.assertLess(min(w_boost[0]["bearing_deg"], 360.0 - w_boost[0]["bearing_deg"]), 2.0)

        # maw_mode="none" iken 25 NM boost da sessiz
        sc_none = scenario(25)
        sc_none["world"]["sensor_config"] = {"maw_mode": "none"}
        sim_none = Simulation(sc_none)
        sim_none.step(sim_none.read_flight_commands(), [dict(id="red", target_id="blue")])
        self.assertEqual(sim_none.packet("blue")["warnings"], [])

        # Motor yanma süresi bitince (burn_s + 2 sn) ve henüz pitbull değilken -> orta safha sessiz!
        burn_s = sim_mid.aircraft["red"].missiles[0].profile.burn_s
        for _ in range(int((burn_s + 1.5) * 12)):
            sim_mid.step(cmds)
        m = sim_mid.aircraft["red"].missiles[0]
        if m.state == "in_flight" and not m.seeker.is_pitbull:
            self.assertEqual(sim_mid.packet("blue")["warnings"], [])


class SensorsOffTest(unittest.TestCase):
    def test_enemy_always_seen_and_no_rwr(self):        # world.sensors false: radardan önceki davranış
        sc = scenario(90, red_heading=0.0)              # menzil dışında ve arkada: açıkken görülmezdi
        sc["world"]["sensors"] = False
        sim = Simulation(sc)
        contact = sim.packet("blue")["contacts"][0]
        self.assertEqual((contact["id"], contact["tracked"], contact["source"]), ("red", True, "truth"))
        self.assertEqual(sim.packet("red")["rwr"], [])
        self.assertEqual(sim.events["blue"], [])


class DirectModeTest(unittest.TestCase):
    def test_bank_and_g(self):
        sim = Simulation(scenario(70))
        commands = sim.read_flight_commands()
        commands[0] = dict(id="blue", mode="direct", bank_deg=60.0, g=2.0, throttle=0.6)
        for _ in range(12 * 5):
            sim.step(commands)
        model = sim.aircraft["blue"].model
        self.assertAlmostEqual(model.roll_deg, 60.0, delta=3.0)
        self.assertAlmostEqual(model.load_factor, 2.0, delta=0.3)
        self.assertEqual(sim.packet("blue")["own"]["applied_command"]["mode"], "direct")
        roundtrip = sim.read_flight_commands()[0]
        self.assertEqual(roundtrip["mode"], "direct")
        self.assertAlmostEqual(roundtrip["bank_deg"], 60.0)
        self.assertAlmostEqual(roundtrip["g"], 2.0)

    def test_gear_stays_retracted_and_negative_alt_rejected(self):
        sim = Simulation(scenario(70))
        commands = sim.read_flight_commands()
        for _ in range(12 * 6):
            sim.step(commands)
        fdm = sim.aircraft["blue"].model.fdm
        self.assertEqual(fdm["gear/gear-cmd-norm"], 0.0)
        self.assertEqual(fdm["gear/gear-pos-norm"], 0.0)
        commands[0]["altitude_m"] = -100.0
        with self.assertRaises(ValueError):
            sim.step(commands)

    def test_radar_high_pitch_and_no_free_datalink(self):
        # 80° burun yukarıda, tepedeki hedef azimut=0°, yükseliş=+10° okunmalı
        class DummyModel:
            yaw_deg = 90.0
            pitch_deg = 80.0

        class DummyAircraft:
            model = DummyModel()

        radar = Simulation(scenario(30)).aircraft["blue"].radar
        az, el = radar.angles_deg(DummyAircraft(), [0.0, 0.0, -1000.0])
        self.assertAlmostEqual(az, 0.0, delta=1e-6)
        self.assertAlmostEqual(el, 10.0, delta=1e-6)

        # Hedef arkadayken (radar görmüyorken) atılan füze ilk adımda ücretsiz datalink almamalı
        sim = Simulation(scenario(-30, red_heading=0.0))
        sim.step(sim.read_flight_commands(), [dict(id="blue", target_id="red")])
        self.assertEqual(sim.aircraft["blue"].missiles[0].seeker.mode, "none")

    def test_invalid_direct_rejected(self):
        sim = Simulation(scenario(70))
        commands = sim.read_flight_commands()
        commands[0] = dict(id="blue", mode="direct", bank_deg=60.0, g=12.0, throttle=0.6)
        with self.assertRaises(ValueError):
            sim.step(commands)


if __name__ == "__main__":
    unittest.main()
