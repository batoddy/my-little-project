"""Protokol v3 mesaj zarfı: {"kind", "tick", "data"}, satır başına bir JSON.

Taşıma yolundan bağımsızdır: aynı satır TCP'de (sim'in TcpGateway'i) de fonksiyon çağrısında (süreç içi kontrolcüler)
da kullanılır. C++ karşılığı: projects/otopilot-cpp/io/messages.hpp.
"""
import json
from dataclasses import dataclass

MAX_MESSAGE_BYTES = 1024 * 1024  # Satır sonu dahil en fazla 1 MiB.


@dataclass
class Message:
    kind: str
    tick: int
    data: dict

    def __post_init__(self):
        if self.kind not in ("hello", "hello_ack", "state", "command", "end"):
            raise ValueError("Mesaj kind alanı hello, hello_ack, state, command veya end olmalı.")
        if type(self.tick) is not int or self.tick < 0:
            raise ValueError("Mesaj tick alanı negatif olmayan tam sayı olmalı.")
        if not isinstance(self.data, dict):
            raise ValueError("Mesaj data alanı JSON nesnesi olmalı.")

    def encode(self):   # asdict kullanılmaz: data'nın derin kopyasını çıkarır, her tick paket kadar boşa iş (çıktı aynı)
        text = json.dumps(dict(kind=self.kind, tick=self.tick, data=self.data), ensure_ascii=False, allow_nan=False)
        return (text + "\n").encode("utf-8")

    @classmethod
    def decode(cls, line):
        value = json.loads(line)
        if not isinstance(value, dict) or set(value) != {"kind", "tick", "data"}:
            raise ValueError("Mesaj kind, tick ve data alanlarından oluşmalı.")
        return cls(**value)
