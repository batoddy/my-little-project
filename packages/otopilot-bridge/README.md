# otopilot-bridge

C++ otopilotu (`projects/otopilot-cpp`) TCP yerine **süreç içinde** çalıştıran adaptör. C++ tarafı `otopilot_bridge.dll`
(C arayüzü: [bridge/otopilot_bridge.hpp](../../projects/otopilot-cpp/bridge/otopilot_bridge.hpp)), Python tarafı `ctypes`.
Mesajlar ve kabul kuralları TCP'dekinin aynısıdır (protokol v3, [bvr-protocol](../bvr-protocol/README.md)); yalnız taşıma
yolu fonksiyon çağrısıdır. Testle doğrulandı: aynı senaryoda DLL yolu TCP yoluyla her tick **birebir aynı** kararı verir.

Yalnız `bvr-protocol`'e bağımlıdır. Simülatör bu paketi bilmez; onu fabrika yoluyla kullanır.

## İçerik

```
otopilot_bridge/
  native.py       CppBridge: DLL'in ctypes katmanı; start(hello) → hello_ack, step(state) → command (oturumsuz)
  controller.py   CppController: oturuma takılan kontrolcü (sim'in TcpGateway'inin ikizi); fabrika cpp_controller
tests/test_kopru.py   TCP ile birebirlik, aynı süreçte iki köprü, hata yolları
```

## Kurulum

```powershell
cmake --build projects/otopilot-cpp/build                              # main.exe ve otopilot_bridge.dll (ilk kurulum: otopilot-cpp/GELISTIRME.md)
.venv\Scripts\python.exe -m pip install --no-deps -e packages\otopilot-bridge
```

DLL yolu: fabrikaya verilen `dll` > `OTOPILOT_BRIDGE_DLL` ortam değişkeni > `projects/otopilot-cpp/otopilot_bridge.dll`.

## Kullanım

**Sim'de** (tek komut; `main.exe` ve ikinci terminal gerekmez, kayıt BVR-Viewer'da açılır):

```powershell
python packages\bvr-sim\simulator\main.py --controller blue=python:otopilot_bridge.controller:cpp_controller --controller red=pilot:pilot_v4.1
```

Ayarla (`pilots.yaml` uzun biçimi): `blue: {type: python, factory: "otopilot_bridge.controller:cpp_controller", args: {dll: <yol>}}`.
İki uçağa da yazılırsa C++'a karşı C++ tek süreçte koşar.

**Python'dan** (toplu maç, değerlendirme):

```python
from simulator.session import Session
from otopilot_bridge.controller import cpp_controller
result = Session(scenario, {"blue": cpp_controller("blue", scenario), "red": kirmizi_kontrolcu}).run()
```

**Oturumsuz** (taklit verisi, gölge mod, kayıt tekrarı):

```python
from otopilot_bridge.native import CppBridge
with CppBridge() as bridge:
    hello_ack = bridge.start(hello_message, "blue")
    command = bridge.step(state_message)          # her tick: C++'ın FSM'i geçişlerini tick tick izler
```

## Kurallar

- **Bir köprü = bir C++ `Sim` = bir uçak.** Aynı süreçte istenen kadar köprü olabilir (C++'ta global durum yok, testle doğrulandı);
  bir köprü tek iş parçacığından kullanılır.
- **C++ her tick çağrılır** (`hello_ack.decision_every_ticks = 1`).
- **C arayüzü sürümü** (`OTP_API_VERSION`, Python'da `API_VERSION`): C imzası ya da kuralı değişince iki yerde birlikte artırılır; uyuşmazsa
  DLL yüklenirken açık hata verilir.
- C++ hatası Python'a açıklamasıyla `RuntimeError` olarak gelir; hiçbir C++ istisnası DLL sınırını geçmez. Bellek hatası (segfault)
  yakalanamaz, süreci kapatır.
- Windows, yüklü DLL'i kilitler: yeniden derlemeden önce DLL'i kullanan Python süreçlerini kapatın.

## Maliyet

Tick başına köprü ≈ 0.28 ms (Python kodlama 0.08 + C++ 0.17 + çözme 0.03), Python kurallı pilotu ≈ 0.04 ms (2026-12-28 ölçümü,
varsayılan senaryo). C++'ın her tick ürettiği hesap kanalları (33 kanal) bunun bir kısmıdır.

## Testler

```powershell
.venv\Scripts\python.exe -m pytest packages\otopilot-bridge\tests -q      # DLL ve main.exe yoksa ilgili testler atlanır
```
