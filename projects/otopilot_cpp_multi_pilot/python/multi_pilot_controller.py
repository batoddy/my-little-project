"""otopilot_cpp_multi_pilot/otopilot_bridge.dll icin Python kontrolcu ve kopyasiz ctypes adaptoru.

Kullanim (bvr-sim oturumu veya dogrudan Python icinde):
    from multi_pilot_controller import MultiPilotController, list_presets
    ctrl_blue = MultiPilotController("blue", preset="standart_skate", is_2d=True, seed=1)
    ctrl_red  = MultiPilotController("red",  preset="banzai",         is_2d=True, seed=2)
"""
from __future__ import annotations

import ctypes
import weakref
from functools import lru_cache
from pathlib import Path

from bvr_protocol.controller import Controller, read_command, read_hello_ack
from bvr_protocol.message import Message

API_VERSION = 1
OTP_OK = 0
DEFAULT_DLL_PATH = Path(__file__).resolve().parents[1] / "otopilot_bridge.dll"


@lru_cache(maxsize=None)
def load_multi_library(path: str):
    lib = ctypes.CDLL(path)
    lib.otp_api_version.restype = ctypes.c_int
    lib.otp_create.restype = ctypes.c_void_p
    lib.otp_destroy.argtypes = [ctypes.c_void_p]
    lib.otp_set_preset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_double,
    ]
    lib.otp_set_preset.restype = ctypes.c_int
    lib.otp_list_presets.restype = ctypes.c_char_p
    lib.otp_start.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.otp_start.restype = ctypes.c_int
    lib.otp_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.otp_step.restype = ctypes.c_int
    lib.otp_last_error.argtypes = [ctypes.c_void_p]
    lib.otp_last_error.restype = ctypes.c_char_p
    if lib.otp_api_version() != API_VERSION:
        raise RuntimeError(f"Beklenmeyen OTP_API_VERSION: {lib.otp_api_version()}")
    return lib


def list_presets(dll: str | Path | None = None) -> list[str]:
    lib = load_multi_library(str(Path(dll or DEFAULT_DLL_PATH).resolve()))
    raw = lib.otp_list_presets().decode("utf-8")
    return [item.strip() for item in raw.split(",") if item.strip()]


class MultiPilotBridge:
    def __init__(
        self,
        preset: str = "standart_skate",
        is_2d: bool = True,
        seed: int = 0,
        jitter_pct: float = 0.0,
        dll: str | Path | None = None,
    ):
        resolved = Path(dll or DEFAULT_DLL_PATH).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"DLL bulunamadi: {resolved}")
        self.lib = load_multi_library(str(resolved))
        self.handle = self.lib.otp_create()
        if not self.handle:
            raise MemoryError("otp_create basarisiz")
        self._destroy = weakref.finalize(self, self.lib.otp_destroy, self.handle)
        self.set_preset(preset, is_2d=is_2d, seed=seed, jitter_pct=jitter_pct)

    def set_preset(self, preset: str, is_2d: bool = True, seed: int = 0, jitter_pct: float = 0.0):
        status = self.lib.otp_set_preset(
            self.handle,
            preset.encode("utf-8"),
            1 if is_2d else 0,
            int(seed) & 0xFFFFFFFF,
            float(jitter_pct),
        )
        if status != OTP_OK:
            err = self.lib.otp_last_error(self.handle).decode("utf-8", errors="replace")
            raise RuntimeError(f"otp_set_preset hatasi: {err}")

    def start(self, hello: Message, aircraft_id: str) -> Message:
        out = ctypes.c_char_p()
        status = self.lib.otp_start(self.handle, hello.encode(), aircraft_id.encode("utf-8"), ctypes.byref(out))
        if status != OTP_OK:
            err = self.lib.otp_last_error(self.handle).decode("utf-8", errors="replace")
            raise RuntimeError(f"otp_start hatasi: {err}")
        return Message.decode(out.value)

    def step(self, state: Message) -> Message:
        out = ctypes.c_char_p()
        status = self.lib.otp_step(self.handle, state.encode(), ctypes.byref(out))
        if status != OTP_OK:
            err = self.lib.otp_last_error(self.handle).decode("utf-8", errors="replace")
            raise RuntimeError(f"otp_step hatasi: {err}")
        return Message.decode(out.value)

    def close(self):
        self._destroy()
        self.handle = None


class MultiPilotController(Controller):
    wants_all_packets = True
    decision_every_ticks = 1

    def __init__(
        self,
        aircraft_id: str,
        preset: str = "standart_skate",
        is_2d: bool = True,
        seed: int = 0,
        jitter_pct: float = 0.0,
        dll: str | Path | None = None,
    ):
        self.aircraft_ids = (aircraft_id,)
        self.preset = preset
        self.bridge = MultiPilotBridge(preset=preset, is_2d=is_2d, seed=seed, jitter_pct=jitter_pct, dll=dll)
        self.hello_ack = None

    def start(self, hello, packets):
        aid = self.aircraft_ids[0]
        reply = self.bridge.start(Message("hello", 0, dict(hello, available=[aid])), aid)
        self.hello_ack = read_hello_ack(reply.data, [aid])
        return {aid: self.hello_ack.info}

    def decide(self, tick, time_s, packets):
        outputs = {}
        if tick % self.hello_ack.info.decision_every_ticks == 0:
            visible = packets
            if self.hello_ack.truth == "own":
                visible = {aid: packets[aid] for aid in self.aircraft_ids}
            cmd = self.bridge.step(Message("state", tick, dict(time_s=time_s, aircraft=visible)))
            outputs = read_command(cmd.data, self.aircraft_ids)
        return outputs

    def finish(self, tick, outcome):
        self.bridge.close()


def multi_pilot_controller(aircraft_id, scenario, preset="standart_skate", is_2d=True, seed=0, jitter_pct=0.0, dll=None):
    return MultiPilotController(
        aircraft_id,
        preset=preset,
        is_2d=is_2d,
        seed=seed,
        jitter_pct=jitter_pct,
        dll=dll,
    )
