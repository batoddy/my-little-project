"""C++ otopilotu süreç içi protokol v3 kontrolcüsü olarak: sim'in TCP geçidinin (TcpGateway) ikizi, taşıma yolu ctypes.

Mesajlar ve kabul kuralları TCP'dekinin aynısıdır (bvr_protocol.controller): C++ aynı girdiyi alır, aynı kararı verir.
Sim'de:  --controller blue=python:otopilot_bridge.controller:cpp_controller
"""
from bvr_protocol.controller import Controller, read_command, read_hello_ack
from bvr_protocol.message import Message
from otopilot_bridge.native import CppBridge


class CppController(Controller):
    """Bir uçağı C++ otopilotuyla uçurur. dll: otopilot_bridge.dll yolu (None: ortam değişkeni ya da varsayılan)."""
    wants_all_packets = True        # truth: all ise C++ düşmanın paketini de okur; own ise decide yalnız kendininkini verir
    decision_every_ticks = 1        # her tick çağrılır; C++'ın bildirdiği sıklığa decide içinde bakılır

    def __init__(self, aircraft_id, dll=None):
        self.aircraft_ids = (aircraft_id,)
        self.bridge = CppBridge(dll)
        self.hello_ack = None

    def start(self, hello, packets):
        aircraft_id = self.aircraft_ids[0]
        reply = self.bridge.start(Message("hello", 0, dict(hello, available=[aircraft_id])), aircraft_id)
        self.hello_ack = read_hello_ack(reply.data, [aircraft_id])   # tek uçak boşta: kabul edilirse yönetilen o
        return {aircraft_id: self.hello_ack.info}

    def decide(self, tick, time_s, packets):
        outputs = {}
        if (tick % self.hello_ack.info.decision_every_ticks == 0):
            visible = packets
            if (self.hello_ack.truth == "own"):
                visible = {aircraft_id: packets[aircraft_id] for aircraft_id in self.aircraft_ids}
            command = self.bridge.step(Message("state", tick, dict(time_s=time_s, aircraft=visible)))
            outputs = read_command(command.data, self.aircraft_ids)
        return outputs

    def finish(self, tick, outcome):
        self.bridge.close()


# Sim fabrikası: fabrika(uçak id, senaryo, **ayarlar). Senaryo kullanılmaz: C++ uçakları ve silahları hello'dan okur.
def cpp_controller(aircraft_id, scenario, dll=None):
    controller = CppController(aircraft_id, dll)
    return controller
