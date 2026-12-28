"""Mesaj zarfı ve kontrolcü kabul kuralları (sim'siz birim testleri): Message, read_hello_ack, read_command.
Bu kuralları sim'in TCP geçidi ve süreç içi kontrolcüler (C++ köprüsü) birlikte kullanır.
Koşma: .venv/Scripts/python.exe -m pytest packages/bvr-protocol/tests -q
"""
import pytest

from bvr_protocol.controller import ControllerOutput, read_command, read_hello_ack
from bvr_protocol.message import Message

AVAILABLE = ["blue", "red"]


def hello_ack(**fields):
    data = dict(protocol="3.0", controller=dict(name="test", kind="cpp", version="1.0"), aircraft=["blue"], truth="all",
                decision_every_ticks=1, annotations=dict(blue=dict(channels=[dict(key="note", type="text")])))
    data.update(fields)
    return data


def test_mesaj_kodlanip_cozulunce_aynisi_doner():
    message = Message("state", 7, dict(time_s=0.5, aircraft={}))
    line = message.encode()
    assert line.endswith(b"\n")
    assert Message.decode(line) == message


@pytest.mark.parametrize("kind, tick, data", [("bilinmeyen", 0, {}), ("state", -1, {}), ("state", 0, [])])
def test_mesaj_gecersiz_zarfi_reddeder(kind, tick, data):
    with pytest.raises(ValueError):
        Message(kind, tick, data)


def test_hello_ack_kabul_edilir():
    accepted = read_hello_ack(hello_ack(), AVAILABLE)
    assert accepted.aircraft_ids == ["blue"] and accepted.truth == "all"
    assert (accepted.info.name, accepted.info.kind, accepted.info.version) == ("test", "cpp", "1.0")
    assert accepted.info.channels == dict(blue=[dict(key="note", type="text")])


def test_hello_ack_ucak_listesi_bossa_bostaki_butun_ucaklar_istenir():
    assert read_hello_ack(hello_ack(aircraft=[]), AVAILABLE).aircraft_ids == AVAILABLE


@pytest.mark.parametrize("fields", [dict(protocol="2.0"), dict(aircraft=["green"]), dict(truth="hepsi"),
                                    dict(decision_every_ticks=0)])
def test_hello_ack_sozlesmeye_uymayani_reddeder(fields):
    with pytest.raises(ValueError):
        read_hello_ack(hello_ack(**fields), AVAILABLE)


def test_komut_okunur():
    flight = dict(mode="target", heading_deg=90.0, altitude_m=9000.0, throttle=0.5)
    outputs = read_command(dict(aircraft=[dict(id="blue", flight=flight, launch=[dict(target_id="red")])]), ["blue"])
    assert outputs == dict(blue=ControllerOutput(flight=flight, launch=[dict(target_id="red")], annotations={}))


@pytest.mark.parametrize("data", [dict(aircraft={}), dict(aircraft=[dict(id="red", flight={})]), dict(aircraft=[])])
def test_komut_sozlesmeye_uymayani_reddeder(data):
    with pytest.raises(ValueError):
        read_command(data, ["blue"])
