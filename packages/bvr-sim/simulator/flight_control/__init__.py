"""Uçuş kontrolü: C++ uçuş komutunu her fizik adımında kumanda girdisine çevirir.

Arayüz: controller.update(command, model) → model.set_controls(...) çağrılır.
Yöntem: NASA AML (TASARIM.md), aml.AMLController. NeutralControl: çubuk nötr, karşılaştırma ve deneme için.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class FlightCommand:
    """C++'tan gelen uçuş hedefi (TCP mesajındaki alanlar)."""
    heading_deg: float
    altitude_m: float
    throttle: float                      # 0..1; 0.5 üstü art yakıcı (eski sim scenario.yaml notu)
    g_limit: Optional[float] = None      # dönüşte çekilecek en büyük yük; None: kontrolcünün varsayılanı
    mode: str = "target"                 # "target": yön/irtifa; "direct": yatış + g (protokol v2.1); "stick": ham çubuk (yalnız süreç içi)
    bank_deg: Optional[float] = None     # direct: istenen yatış, derece (+ sağ)
    g: Optional[float] = None            # direct: istenen yük faktörü
    aileron: float = 0.0                 # stick: −1..1, JSBSim fcs/*-cmd-norm (+ sağa yatış)
    elevator: float = 0.0                # stick: −1..1 (− çek, burun yukarı)
    rudder: float = 0.0                  # stick: −1..1


class NeutralControl:
    """Çubuk nötr, gaz komuttan. Uçuş kontrolü yazılana kadar iskelet testleri için."""

    def __init__(self, parameters=None):                # AMLController ile aynı imza; kazanç kullanmaz
        pass

    def update(self, command, model):
        model.set_controls(aileron=0.0, elevator=0.0, rudder=0.0, throttle=command.throttle)
