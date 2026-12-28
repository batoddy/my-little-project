"""otopilot_bridge.dll'in ctypes katmanı: C arayüzünü (projects/otopilot-cpp/bridge/otopilot_bridge.hpp) Python'a açar.

Bir CppBridge = bir C++ Sim = yönetilen bir uçak. Girdi ve çıktı protokol v3 mesajlarıdır (bvr_protocol.message.Message).
Oturumdan bağımsızdır: kontrolcü (controller.py), taklit verisi toplama ve gölge mod aynı katmanı kullanır.
DLL yolu: verilen yol > OTOPILOT_BRIDGE_DLL ortam değişkeni > projects/otopilot-cpp/otopilot_bridge.dll.
"""
import ctypes
import os
import weakref
from functools import lru_cache
from pathlib import Path

from bvr_protocol.message import Message

API_VERSION = 1                                    # otopilot_bridge.hpp OTP_API_VERSION ile aynı olmalı
OTP_OK = 0
DLL_ENVIRONMENT_VARIABLE = "OTOPILOT_BRIDGE_DLL"
DEFAULT_DLL_PATH = Path(__file__).resolve().parents[3] / "projects" / "otopilot-cpp" / "otopilot_bridge.dll"


def dll_path(path=None):
    resolved = Path(path or os.environ.get(DLL_ENVIRONMENT_VARIABLE) or DEFAULT_DLL_PATH).resolve()
    if (not resolved.is_file()):
        raise FileNotFoundError(f"C++ köprüsü yok: {resolved}. Derleme: cmake --build projects/otopilot-cpp/build "
                                "(ilk kurulum: projects/otopilot-cpp/GELISTIRME.md)")
    return resolved


# DLL bir kez yüklenir (yol başına); imzalar burada tanımlanır, C arayüzünün sürümü denetlenir.
@lru_cache(maxsize=None)
def load_library(path):
    library = ctypes.CDLL(path)
    library.otp_api_version.restype = ctypes.c_int
    library.otp_create.restype = ctypes.c_void_p
    library.otp_destroy.argtypes = [ctypes.c_void_p]
    library.otp_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    library.otp_start.restype = ctypes.c_int
    library.otp_step.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    library.otp_step.restype = ctypes.c_int
    library.otp_last_error.argtypes = [ctypes.c_void_p]
    library.otp_last_error.restype = ctypes.c_char_p
    version = library.otp_api_version()
    if (version != API_VERSION):
        raise RuntimeError(f"C++ köprüsünün arayüz sürümü {version}, bu adaptör {API_VERSION} bekliyor: {path}")
    return library


class CppBridge:
    """Bir C++ Sim'i: start bir kez (hello → hello_ack), step her tick (state → command).
    close ya da with bloğu C++ nesnesini siler; unutulursa Python nesnesi silinince kendiliğinden silinir."""

    def __init__(self, path=None):
        self.library = load_library(str(dll_path(path)))
        self.handle = self.library.otp_create()
        if (not self.handle):
            raise MemoryError("C++ köprüsü oluşturulamadı (otp_create).")
        self._destroy = weakref.finalize(self, self.library.otp_destroy, self.handle)

    # hello mesajı ve yönetilecek uçak → C++'ın hello_ack mesajı.
    def start(self, hello, aircraft_id):
        hello_ack = self.call(self.library.otp_start, hello, aircraft_id.encode("utf-8"))
        self.expect(hello_ack, "hello_ack", hello.tick)
        return hello_ack

    # state mesajı → C++'ın command mesajı (aynı tick).
    def step(self, state):
        command = self.call(self.library.otp_step, state)
        self.expect(command, "command", state.tick)
        return command

    def close(self):
        self._destroy()
        self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    # Mesaj satırı C++'a gider, C++'ın satırı geri gelir. C++ hata verirse açıklamasıyla RuntimeError.
    def call(self, function, message, *arguments):
        if (self.handle is None):
            raise RuntimeError("C++ köprüsü kapalı.")
        output = ctypes.c_char_p()
        status = function(self.handle, message.encode(), *arguments, ctypes.byref(output))
        if (status != OTP_OK):
            error = self.library.otp_last_error(self.handle).decode("utf-8", errors="replace")
            raise RuntimeError(f"C++ otopilot hatası: {error}")
        return Message.decode(output.value)

    @staticmethod
    def expect(message, kind, tick):   # TCP geçidindeki sıra kuralı: aynı tür, aynı tick
        if (message.kind != kind or message.tick != tick):
            raise ValueError(f"C++'tan {kind} (tick {tick}) bekleniyordu, {message.kind} (tick {message.tick}) geldi.")
