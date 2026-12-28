"""C++ köprüsü testleri: DLL yolu TCP yoluyla birebir aynı kararı verir; aynı süreçte iki köprü birbirini etkilemez;
hatalar Python'a açıklamasıyla gelir. DLL ve main.exe derlenmiş olmalı (yoksa testler atlanır):
  cmake --build projects/otopilot-cpp/build
Koşma: .venv/Scripts/python.exe -m pytest packages/otopilot-bridge/tests -q
"""
import copy
import subprocess
import threading
import time
from pathlib import Path

import pytest

from bvr_protocol.controller import Controller
from bvr_protocol.message import Message
from otopilot_bridge.controller import cpp_controller
from otopilot_bridge.native import DEFAULT_DLL_PATH, CppBridge

MAIN_EXE = Path(DEFAULT_DLL_PATH).with_name("main.exe")
PORT = 6171
DURATION_S = 300.0   # varsayılan senaryoda (~72 NM) atış, savunma ve durum geçişleri bu sürede oluşur; 60 s'de yalnız düz uçuş

needs_dll = pytest.mark.skipif(not DEFAULT_DLL_PATH.is_file(), reason="otopilot_bridge.dll derlenmemiş")
needs_main = pytest.mark.skipif(not MAIN_EXE.is_file(), reason="main.exe derlenmemiş")


class RecordingController(Controller):
    """Bir kontrolcüyü sarar, verdiği her kararı (tick, uçak, çıktı) listeye yazar."""

    def __init__(self, inner, decisions):
        self.inner, self.decisions = inner, decisions
        self.aircraft_ids = inner.aircraft_ids
        self.wants_all_packets = inner.wants_all_packets
        self.decision_every_ticks = inner.decision_every_ticks

    def start(self, hello, packets):
        return self.inner.start(hello, packets)

    def decide(self, tick, time_s, packets):
        outputs = self.inner.decide(tick, time_s, packets)
        self.decisions += [(tick, aircraft_id, output) for aircraft_id, output in sorted(outputs.items())]
        return outputs

    def observe(self, tick, time_s, packets):
        self.inner.observe(tick, time_s, packets)

    def finish(self, tick, outcome):
        self.inner.finish(tick, outcome)


def short_scenario():
    from simulator.scenario import load_scenario
    scenario = copy.deepcopy(load_scenario())
    scenario["world"]["duration_s"] = DURATION_S
    return scenario


# controllers: {uçak id: Controller}; aynı nesne birden çok uçağı yönetebilir. Dönüş: (kararlar, sonuç).
def run_session(scenario, controllers):
    from simulator.session import Session
    decisions = []
    recordings = {}                                               # her kontrolcü bir kez sarılır (TCP geçidi iki uçağı yönetebilir)
    for controller in controllers.values():
        recordings.setdefault(id(controller), RecordingController(controller, decisions))
    wrapped = {aircraft_id: recordings[id(controller)] for aircraft_id, controller in controllers.items()}
    result = Session(scenario, wrapped).run()
    decisions.sort(key=lambda decision: (decision[0], decision[1]))   # tick, uçak: kontrolcülerin çağrılma sırasından bağımsız
    return decisions, result


# Her uçak için bir main.exe; sim dinlemeye başlayana kadar bağlanmayı yeniden dener (main.exe kendisi denemez).
def start_main_exe_clients(aircraft_ids):
    def run(aircraft_id):
        deadline = time.monotonic() + 30.0
        while (time.monotonic() < deadline):
            finished = subprocess.run([str(MAIN_EXE), "--aircraft", aircraft_id, "127.0.0.1", str(PORT)], capture_output=True)
            if (b"baglanilamadi" not in finished.stderr):
                return
            time.sleep(0.1)

    threads = [threading.Thread(target=run, args=(aircraft_id,), daemon=True) for aircraft_id in aircraft_ids]
    for thread in threads:
        thread.start()
    return threads


def run_over_tcp(scenario, cpp_ids, python_controllers):
    from simulator.remote import TcpGateway
    threads = start_main_exe_clients(cpp_ids)
    with TcpGateway("127.0.0.1", PORT, cpp_ids) as gateway:
        decisions, result = run_session(scenario, {**{aircraft_id: gateway for aircraft_id in cpp_ids}, **python_controllers})
    for thread in threads:
        thread.join(timeout=30.0)
    return decisions, result


def red_rule_pilot(scenario):
    from bvr_pilots.controller import pilot_controller
    return {"red": pilot_controller("red", scenario, file="pilot_v4.1")}


# Karşılaştırma anlamlı olsun: C++ gerçekten angajmana girmiş (atış emri var, durum makinesi geçiş yapmış) olmalı.
def assert_engaged(decisions, aircraft_id):
    outputs = [output for _, decided_id, output in decisions if (decided_id == aircraft_id)]
    assert sum(len(output.launch) for output in outputs) > 0
    assert len({output.annotations["state"] for output in outputs}) > 1


@needs_dll
@needs_main
def test_dll_yolu_tcp_yoluyla_birebir_ayni_karari_verir():
    scenario = short_scenario()
    over_dll = run_session(scenario, {"blue": cpp_controller("blue", scenario), **red_rule_pilot(scenario)})
    over_tcp = run_over_tcp(scenario, ["blue"], red_rule_pilot(scenario))
    assert_engaged(over_dll[0], "blue")
    assert over_dll == over_tcp


@needs_dll
@needs_main
def test_ayni_surecte_iki_kopru_iki_ayri_main_exe_ile_ayni_sonucu_verir():
    scenario = short_scenario()
    over_dll = run_session(scenario, {aircraft_id: cpp_controller(aircraft_id, scenario) for aircraft_id in ("blue", "red")})
    over_tcp = run_over_tcp(scenario, ["blue", "red"], {})
    assert_engaged(over_dll[0], "blue")
    assert over_dll == over_tcp


@needs_dll
def test_cpp_hatasi_aciklamasiyla_python_hatasina_doner():
    with CppBridge() as bridge:
        with pytest.raises(RuntimeError, match="hello"):
            bridge.step(Message("state", 1, {}))                  # hello'dan önce state


@needs_dll
def test_kapali_kopru_kullanilamaz():
    bridge = CppBridge()
    bridge.close()
    bridge.close()                                                # ikinci kapatma bir şey yapmaz
    with pytest.raises(RuntimeError, match="kapalı"):
        bridge.step(Message("state", 1, {}))


def test_dll_yoksa_derleme_yolunu_soyler(tmp_path):
    with pytest.raises(FileNotFoundError, match="cmake --build"):
        CppBridge(tmp_path / "yok.dll")
