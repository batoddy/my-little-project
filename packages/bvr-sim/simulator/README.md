# Simülatör

Değiştirme ve yapılandırma: [GELISTIRME.md](../GELISTIRME.md)

BVRGym'den bağımsız Python simülasyonu: JSBSim F-16, NASA AML uçuş kontrolü, füze (3-DOF, arayıcı, güdüm, tapa),
isteğe bağlı sensörler (radar, RWR), oturum döngüsü ve kayıt. Kontrolcülerle sözleşme protokol v3, kayıt biçimi kayıt
spesifikasyonu v1'dir ([bvr-protocol](../../bvr-protocol/README.md)). Değerler kaynaklıdır; kaynaklar [KAYNAKLAR.md](KAYNAKLAR.md)'de
ve satırların yanında yorum olarak.

## Python'dan kullanım

Config dosyası, TCP ve kontrolcü sınıfı gerekmez. Değiştirerek başlamak için: [examples/sablon.py](../../../examples/sablon.py).

```python
from simulator import Sim

sim = Sim(duration_s=300, record="deneme")            # record verilmezse kayıt yok
mavi = sim.add_aircraft("mavi", team="Blue", lat=59.0, lon=18.0, alt_m=10000, speed_mps=300, heading_deg=0)
kirmizi = sim.add_aircraft("kirmizi", team="Red", lat=59.5, lon=18.0, heading_deg=180)
mavi.add_missile("aim120c5", count=4)

durum = sim.reset()                                   # {"time_s", "aircraft": {id: protokol v3 paketi}}
while not sim.done:
    mavi.fly(heading_deg=20, altitude_m=9000, throttle=0.8)
    if mavi.ammo == 4 and mavi.range_nm(kirmizi) < 20:
        mavi.fire(kirmizi)
    durum = sim.step()                                # 1/12 s
```

| Çağrı | Ne yapar |
|---|---|
| `fly(heading_deg, altitude_m, throttle, g_limit)` | Otopilot: yön ve irtifa hedefi |
| `fly(bank_deg, g, throttle)` | Otopilot: yatış ve yük |
| `stick(aileron, elevator, rudder, throttle)` | Ham çubuk, otopilot kapalı (− elevator: çek) |
| `fire(hedef, missile=ad)` | Bir sonraki adımda atış; sonuç `events`'te |
| `set_start(...)` + `reset()` | Aynı kurulumu başka başlangıçla yeniden koş |
| `range_nm`, `bearing_deg`, `state`, `events`, `ammo`, `is_alive` | Okuma |

Komutlar yenisi gelene kadar sürer. Uçak ve füzeler ilk `reset()`'ten önce eklenir. Kendi uçak ve füze profilin:
[GELISTIRME.md](../GELISTIRME.md#4-uçak-ya-da-füze-eklemek-parametre-değiştirmek). Şu an yalnız F-16 var; başka bir uçakta otopilot ayarı yapılmalı.

## Çalıştırma

```
python packages/bvr-sim/simulator/main.py [--name ad] [--altitude m] [--throttle 0..1] [--range NM] [--duration s]
                                          [--port n] [--pilots dosya.yaml] [--controller uçak=tür ...] [--live [--control-port n]]
```

Her uçağı bir kontrolcü yönetir: [pilots.yaml](pilots.yaml) (varsayılan: blue `tcp`, red `pilot:pilot_v4.1`; başkası
`--pilots <dosya>`), üstüne `--controller`; ikisinde de yoksa `tcp`. Senaryo (`scenario.yaml`) yalnız dünyayı ve uçakları tanımlar.
Türler: `tcp`, `operator`, `pilot:<ad|yol.yaml>`, `model:<yol.zip>`, `python:<modül:fonksiyon>` (ayrıntı: [GELISTIRME.md](../GELISTIRME.md)).
`tcp` uçaklarda sim sunucudur, C++ otopilot istemci olarak bağlanır; bir süreç bir uçak yönetir
(`main.exe --aircraft blue`, `main.exe --aircraft red`). C++'a karşı C++: `--controller red=tcp`.
C++ otopilot süreç içinde de uçabilir (port ve ikinci terminal yok): `--controller blue=python:otopilot_bridge.controller:cpp_controller`
([packages/otopilot-bridge](../../otopilot-bridge/README.md); sim bu paketi bilmez, fabrika adıyla yükler).

Aynı süreçte (RL, Python pilotları): `simulator.session.Session(senaryo, controllers={uçak id: Controller}, recorder=None)`;
`start()`, `step()`, `run()`. Kontrolcü arayüzü `bvr_protocol.controller`'dadır, `session.py` dışa açar.

**Operatör (`--live`):** gerçek zamanlı akar, duraklatılmış başlar; emirler kontrol portundan (varsayılan 6001) gelir ve
`events.jsonl`'a yazılır. Emri uygulayan, `--controller red=operator` ile seçilen operatör kontrolcüsüdür
(`bvr_pilots.controller:operator_controller`); `operator` türü `--live` olmadan hata verir. Kod `operator_control/live_control.py`,
`main.py`'deki ekler dosya sonundaki "OPERATÖR KONTROLÜ" bölümündedir. Kullanım: [görüntüleyici README](../../../BVR-Viewer/README.md#operatör-kontrolü-canlı-kip).

## Zamanlama

| Büyüklük | Değer | Kaynak |
|---|---|---|
| JSBSim fizik adımı | 1/120 s | BVRGym `scripts/f16_test.xml` (`dt="0.00833333"`) |
| Bir tick | `physics_steps_per_tick` = 10 fizik adımı = 1/12 s | BVRGym `f16_config.py` `Control_time_step=10` |

Uçuş kontrolü her fizik adımında çalışır; kontrolcü kararı `decision_every_ticks`'te bir gelir, arada son komut sürer.

## Dosya yapısı

```
packages/bvr-sim/simulator/
  main.py              giriş: CLI, senaryo → kontrolcüler → Session → kayıt
  sim.py               Python arayüzü: Sim, add_aircraft, add_missile, fly, stick, fire
  session.py           oturum döngüsü (aynı süreç ve TCP için tek döngü)
  remote.py            TCP geçidi (protokol v3: hello / hello_ack / state / command / end; kabul kuralları bvr_protocol.controller'da)
  connector.py         TCP + satır başına JSON (zarf: bvr_protocol.message)
  scenario.py          senaryo okuma, doğrulama, kayıt klasörü
  scenario.yaml        dünya, bağlantı, uçaklar
  simulation.py        Simulation: saat, uçaklar, füzeler; hello / packet / step / fire
  aircraft.py          Aircraft: kimlik, JSBSimModel, uçuş kontrolü, radar, füzeler
  recorder.py          kayıt spesifikasyonu v1 yazıcısı
  vec3.py              3'lü vektör yardımcıları
  physics/             jsbsim_model.py (uçak profilindeki model), atmosphere.py (USSA 1976), earth.py (WGS84)
  flight_control/      NASA AML (aml.py), F-16 FBW adaptörü (fbw.py), parameters.py, TASARIM.md
  weapons/             missile.py (3-DOF), seeker.py, guidance.py, fuze.py, TASARIM.md
  sensors/             radar.py, tracker.py (world.sensors: true iken)
  operator_control/    --live kontrol portu
  data/                füze ve uçak parametreleri (yaml, kaynak notlu)
  jsbsim_data/         JSBSim F-16 ve motor XML'leri (BVRGym kopyası, GPL)
  tests/               pytest birim testleri
  tools/               dış ölçüm betikleri (uçuş testleri, menzil taraması)
  KAYNAKLAR.md         veri ve kod kaynakları
```

## Modüller arası bağlantılar

```mermaid
flowchart TB
    MAIN[main.py] --> SES[Session]
    MAIN --> REC[Recorder]
    MAIN --> GW[remote.TcpGateway]
    SES --> SIM[Simulation]
    SES -->|paket / karar| CTRL[Controller × N]
    GW -.->|Controller| CTRL
    SES --> REC
    SIM --> AC[Aircraft × N]
    AC --> MODEL[JSBSimModel]
    AC --> FC[AMLController]
    FC -->|aileron, elevator, rudder, throttle| MODEL
    AC --> MS[Missile × N]
```
