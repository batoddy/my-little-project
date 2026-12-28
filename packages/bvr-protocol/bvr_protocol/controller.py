"""Kontrolcü arayüzü (protokol v3'ün Python karşılığı). Simülatör, pilot kütüphaneleri ve RL bu tiplerle konuşur;
TCP'deki karşılığı hello_ack (ControllerInfo) ve command (ControllerOutput) mesajlarıdır.

  girdi  : uçağın paketi (protokol v3 state paketi: own, weapons, contacts, warnings, rwr, events) ve zaman
  çıktı  : ControllerOutput(flight, launch, annotations)
             flight      : uçuş komutu {mode: target, heading_deg, altitude_m, throttle, g_limit?} ya da
                           {mode: direct, bank_deg, g, throttle}
             launch      : atış emirleri [{target_id, request_id?}]
             annotations : kayda yazılacak kanal değerleri {anahtar: değer}; kanallar start'ta bildirilir
"""
from dataclasses import dataclass, field

PROTOCOL_VERSION = "3.0"
TRUTH_MODES = ("all", "own")   # hello_ack.truth: all = bütün uçakların paketi, own = yalnız yönettiklerininki


@dataclass
class ControllerInfo:
    """Kontrolcünün kendini tanıtması (TCP'de hello_ack). channels: {uçak id: [kanal]} (bvr-protocol kanal şeması)."""
    name: str
    kind: str                                   # cpp, python, rl, operator ...
    version: str = ""
    decision_every_ticks: int = 1               # karar sıklığı; aradaki tick'lerde son uçuş komutu sürer
    channels: dict = field(default_factory=dict)


@dataclass
class ControllerOutput:
    flight: dict
    launch: list = field(default_factory=list)
    annotations: dict = field(default_factory=dict)


class Controller:
    """Kontrolcü arayüzü. aircraft_ids: yönettiği uçaklar (bir C++ süreci tek uçak, bir Python kontrolcüsü bir ya da daha çok).
    wants_all_packets: True ise decide/observe bütün uçakların paketini alır (ör. düşmanın gerçek paketini okuyan C++).
    decision_every_ticks: None ise start'ta bildirilen sıklık; 1 ise her tick çağrılır, sıklığı kendisi yönetir (TCP geçidi)."""
    aircraft_ids = ()
    wants_all_packets = False
    decision_every_ticks = None

    def start(self, hello, packets):
        """Oturum başı: hello (zamanlama, uçaklar, silahlar) ve ilk paketler. ControllerInfo ya da {uçak id: ControllerInfo} döner."""
        raise NotImplementedError

    def decide(self, tick, time_s, packets):
        """Karar anı: {uçak id: paket} → {uçak id: ControllerOutput}."""
        raise NotImplementedError

    def observe(self, tick, time_s, packets):
        """Her fizik adımından sonra yeni paketler (karar anı olmasa da). İsteğe bağlı."""

    def finish(self, tick, outcome):
        """Oturum sonu: sonuç ve sebep."""


# =====================================================================================================================
# MESAJ VERİSİ → PYTHON TİPLERİ: hello_ack ve command'ın kabul kuralları. Taşıma yolundan bağımsızdır: sim'in TCP
# geçidi ve süreç içi kontrolcüler (ör. C++ köprüsü) aynı kuralla kabul eder. Sözleşmeye uymayan veride ValueError.
# =====================================================================================================================

@dataclass
class HelloAck:
    """Kabul edilmiş bir hello_ack: istemcinin yöneteceği uçaklar, hangi paketleri göreceği ve kendini tanıtması."""
    aircraft_ids: list
    truth: str                                  # TRUTH_MODES'tan biri
    info: ControllerInfo


# available: hello'da istemciye boşta bildirilen uçaklar. hello_ack'te uçak listesi boşsa bunların hepsi istenmiş sayılır.
def read_hello_ack(data, available):
    if (str(data.get("protocol")) != PROTOCOL_VERSION):
        raise ValueError(f"İstemci protokolü {data.get('protocol')!r}; sim {PROTOCOL_VERSION} konuşur.")
    requested = list(data.get("aircraft") or available)
    unknown = [aircraft_id for aircraft_id in requested if (aircraft_id not in available)]
    if (unknown):
        raise ValueError(f"İstemci yönetemeyeceği uçak istedi: {unknown} (boşta: {available})")
    truth = data.get("truth", "all")
    if (truth not in TRUTH_MODES):
        raise ValueError(f"truth {TRUTH_MODES} olmalı.")
    controller = data.get("controller") or {}
    info = ControllerInfo(name=str(controller.get("name", "tcp istemcisi")), kind=str(controller.get("kind", "tcp")),
                          version=str(controller.get("version", "")),
                          decision_every_ticks=int(data.get("decision_every_ticks", 1)),
                          channels={aircraft_id: (data.get("annotations") or {}).get(aircraft_id, {}).get("channels", [])
                                    for aircraft_id in requested})
    if (info.decision_every_ticks < 1):
        raise ValueError("decision_every_ticks en az 1 olmalı.")
    hello_ack = HelloAck(aircraft_ids=requested, truth=truth, info=info)
    return hello_ack


# aircraft_ids: istemcinin yönettiği uçaklar; her biri için tam bir komut beklenir. Dönüş: {uçak id: ControllerOutput}.
def read_command(data, aircraft_ids):
    items = data.get("aircraft")
    if (not isinstance(items, list)):
        raise ValueError("command.aircraft liste olmalı.")
    outputs = {}
    for item in items:
        aircraft_id = item.get("id") if (isinstance(item, dict)) else None
        if (aircraft_id not in aircraft_ids):
            raise ValueError(f"İstemci yönetmediği uçağa komut verdi: {aircraft_id}")
        outputs[aircraft_id] = ControllerOutput(flight=dict(item["flight"]), launch=list(item.get("launch", [])),
                                                annotations=dict(item.get("annotations") or {}))
    missing = [aircraft_id for aircraft_id in aircraft_ids if (aircraft_id not in outputs)]
    if (missing):
        raise ValueError(f"Komutta uçak eksik: {missing}")
    return outputs
