"""Python arayüzü (Sim), profiller ve ham çubuk."""
import shutil
import tempfile
import unittest
from pathlib import Path

from simulator import Sim, define_aircraft, define_missile
from simulator.data import DATA_DIRECTORY, load_aircraft, load_missile
from simulator.physics.jsbsim_model import DATA_ROOT
from simulator.scenario import load_scenario
from simulator.simulation import Simulation


def duel(**settings):
    sim = Sim(**settings)
    blue = sim.add_aircraft("b", team="Blue", lat=59.0)
    red = sim.add_aircraft("r", team="Red", lat=59.4, heading_deg=180)
    return sim, blue, red


class SimTest(unittest.TestCase):
    def test_same_as_engine(self):                       # ince katman: aynı komutlarla motorla birebir aynı uçuş
        sim, blue, _ = duel()
        sim.reset()
        engine = Simulation(sim._scenario)
        commands = engine.read_flight_commands()
        commands[0].update(heading_deg=70.0, altitude_m=9000.0, throttle=0.8)
        blue.fly(heading_deg=70, altitude_m=9000, throttle=0.8)    # bir kez: komut kalıcı
        for _ in range(120):
            state = sim.step()
            engine.step(commands)
        self.assertEqual(state["aircraft"], engine.read_state()["aircraft"])

    def test_chosen_missile_hits_and_reset_repeats(self):
        sim, blue, red = duel(duration_s=120)
        blue.add_missile("aim120c5", 2).add_missile("aim120b_oprf")
        results = []
        for _ in range(2):
            sim.reset()
            self.assertEqual(blue.ammo, 3)
            blue.fire(red, missile="aim120b_oprf")
            sim.step()
            self.assertEqual([(e["type"], e["slot"]) for e in blue.events], [("launch_accepted", 2)])
            while not sim.done:
                sim.step()
            self.assertFalse(red.is_alive)
            results.append(sim.time_s)
        self.assertEqual(*results)
        with self.assertRaises(RuntimeError):
            sim.step()

    def test_commands(self):
        sim, blue, red = duel()
        with self.assertRaises(RuntimeError):
            blue.fly(heading_deg=10)
        sim.reset()
        for bad in (dict(heading_deg=1, g=2), dict(throttle=2), dict(g_limit=20), dict(bank_deg=10)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                blue.fly(**bad)
        with self.assertRaises(ValueError):
            blue.fire(red, missile="aim120c5")           # yüklü değil
        with self.assertRaises(RuntimeError):
            sim.add_aircraft("x")
        blue.fly(bank_deg=60, g=2)
        blue.fly(throttle=0.7)                           # kip korunur
        sim.step()
        command = blue.state["own"]["applied_command"]
        self.assertEqual((command["mode"], command["g"], command["throttle"]), ("direct", 2.0, 0.7))

    def test_stick_bypasses_autopilot(self):
        sim, blue, _ = duel()
        sim.reset()
        blue.stick(aileron=0.3)
        for _ in range(12):
            sim.step()
        self.assertGreater(blue.state["own"]["kinematics"]["roll_deg"], 20.0)
        self.assertEqual(blue.state["own"]["applied_command"]["aileron"], 0.3)
        blue.fly(heading_deg=0, altitude_m=10000)
        for _ in range(12 * 30):
            sim.step()
        own = blue.state["own"]["kinematics"]
        self.assertAlmostEqual(own["roll_deg"], 0.0, delta=3.0)
        self.assertAlmostEqual(own["alt_m"], 10000.0, delta=100.0)

    def test_set_start(self):
        sim, blue, _ = duel()
        sim.reset()
        blue.set_start(alt_m=7000, heading_deg=-90)
        own = sim.reset()["aircraft"]["b"]["own"]["kinematics"]
        self.assertAlmostEqual(own["alt_m"], 7000.0, delta=1.0)
        self.assertAlmostEqual(own["yaw_deg"], 270.0, delta=0.1)

    def test_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            sim, *_ = duel(duration_s=1, record="k", recordings_directory=directory)
            for expected in ("k", "k_2"):                # üzerine yazılmaz
                sim.reset()
                while not sim.done:
                    sim.step()
                self.assertEqual(sim.recording_path.name, expected)
                self.assertTrue((sim.recording_path / "manifest.json").exists())


class ProfileTest(unittest.TestCase):
    def test_unknown_names_rejected(self):
        scenario = load_scenario()
        scenario["agents"]["blue"]["type"] = "F15"       # eskiden sessizce F-16 uçuruyordu
        for action in (lambda: Simulation(scenario), lambda: load_missile("yok"), lambda: load_aircraft("yok.yaml"),
                       lambda: define_missile("x", base="yok")):
            with self.assertRaises(ValueError):
                action()

    def test_defined_in_code(self):
        define_missile("test_fuze", max_g=25.0)
        self.assertEqual((load_missile("test_fuze").max_g, load_missile("test_fuze").profile), (25.0, "test_fuze"))
        self.assertEqual(load_missile("aim120c5").max_g, 30.0)
        define_aircraft("test_f16", g_max=5.0, control=dict(K_PHI=1.0))
        sim = Sim()
        slow = sim.add_aircraft("a", model="test_f16")
        normal = sim.add_aircraft("b")
        sim.reset()
        with self.assertRaises(ValueError):
            slow.fly(bank_deg=0, g=6)
        planes = sim._simulation.aircraft
        self.assertEqual((planes["a"].control.parameters.K_PHI, planes["b"].control.parameters.K_PHI), (1.0, 2.8))
        define_aircraft("test_hatali", control=dict(YOK=1.0))
        broken = Sim()
        broken.add_aircraft("a", model="test_hatali")
        with self.assertRaises(ValueError):
            broken.reset()

    def test_own_folder(self):                           # kullanıcının kendi klasörü: yaml + JSBSim modeli + füze
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            shutil.copytree(DATA_ROOT, folder / "jsb")
            text = (DATA_DIRECTORY / "aircraft" / "f16.yaml").read_text(encoding="utf-8")
            (folder / "benim.yaml").write_text(text + "\njsbsim_root: jsb\n", encoding="utf-8")
            shutil.copy(DATA_DIRECTORY / "missiles" / "aim120c5.yaml", folder / "fuzem.yaml")
            sim = Sim()
            plane = sim.add_aircraft("a", model=folder / "benim.yaml")
            target = sim.add_aircraft("r", team="Red", lat=59.3, heading_deg=180)
            plane.add_missile(folder / "fuzem.yaml")
            sim.reset()
            plane.fire(target, missile=folder / "fuzem.yaml")
            sim.step()
            self.assertEqual(plane.events[0]["type"], "launch_accepted")


if __name__ == "__main__":
    unittest.main()
