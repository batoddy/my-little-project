# bvr-sim: değiştirme ve yapılandırma rehberi

`bvr-sim`, iki uçaklı BVR çatışmasını yürüten simülatördür: JSBSim F-16, NASA AML uçuş kontrolü, füze ve güdüm,
oturum döngüsü (`Session`), TCP kontrolcü geçidi ve kayıt yazıcısı. Nasıl çalıştırılacağı için
[simulator/README.md](simulator/README.md) ve kök [README.md](../../README.md).

Sorumluluğu **dışında**: karar mantığı (C++ otopilot, [bvr-pilots](../bvr-pilots/README.md), RL), mesaj ve kayıt şemaları
([bvr-protocol](../bvr-protocol/GELISTIRME.md)), kaydı gösterme ([BVR-Viewer](../../BVR-Viewer/README.md)). Sim kontrolcünün ne olduğunu
bilmez; paket alır, uçuş komutu, atış ve kanal değerleri alır.

## Dizin haritası

| Yol (`simulator/` altında) | Ne yapar | Ne zaman düzenlenir |
|---|---|---|
| [scenario.yaml](simulator/scenario.yaml) | Dünya, bağlantı, uçaklar (konum, gaz, mühimmat) | Senaryo değişikliği |
| [scenario.py](simulator/scenario.py) | YAML okuma, doğrulama, `RECORDINGS_DIRECTORY` | Yeni senaryo alanı eklerken |
| [main.py](simulator/main.py) | CLI, kontrolcü kurulumu (`build_controllers`), Recorder + Session | Yeni CLI argümanı, yeni kontrolcü türü |
| [sim.py](simulator/sim.py) | Python arayüzü (`from simulator import Sim`): kurulum, `fly`, `stick`, `fire`, `reset`/`step` | Kullanıcıya yeni çağrı eklerken |
| [session.py](simulator/session.py) | Tick döngüsü: paket → karar → step → kayıt; `Controller` arayüzünün yeniden dışa açılışı | Karar sıklığı ya da döngü sırası (dikkat) |
| [remote.py](simulator/remote.py) | TCP geçidi (protokol v3: hello/hello_ack/state/command/end) | Protokole alan eklenince |
| [simulation.py](simulator/simulation.py) | Saat, uçaklar, füzeler; `hello()`, `packet()`, `step()` | Pakete alan eklemek |
| [aircraft.py](simulator/aircraft.py) | Uçak: kimlik, JSBSimModel, FlightControl, füze listesi (`build_missiles`) | Yeni uçak türü |
| [recorder.py](simulator/recorder.py) | Kayıt spesifikasyonu v1 yazıcısı: sütun listeleri, birimler, manifest | Yeni sütun / kanal |
| [physics/jsbsim_model.py](simulator/physics/jsbsim_model.py) | JSBSim sarmalayıcı, `PHYSICS_DT_S` | Fizik adımı, okunan özellikler |
| [jsbsim_data/](simulator/jsbsim_data/aircraft/f16/f16.xml) | F-16 ve motor XML'leri (BVRGym kopyası, GPL) | Uçak aerodinamiği (veri kaynağına dikkat) |
| [flight_control/parameters.py](simulator/flight_control/parameters.py) | AML kazançları ve sınırları, her biri kaynak notlu | Uçuş kontrol ayarı; tasarım: [TASARIM.md](simulator/flight_control/TASARIM.md) |
| [weapons/](simulator/weapons/TASARIM.md) | Füze 3-DOF, güdüm, arayıcı, tapa | Füze davranışı |
| [data/missiles/*.yaml](simulator/data/missiles/aim120c5.yaml), [data/aircraft/f16.yaml](simulator/data/aircraft/f16.yaml) | Füze profili; uçak profili (JSBSim modeli, g sınırları, RCS, radar, `control`) | Füze/uçak parametresi |
| [sensors/](simulator/sensors/radar.py) | Radar, RWR, takip (yalnız `world.sensors: true`) | Sensör modeli |
| [operator_control/live_control.py](simulator/operator_control/live_control.py) | `--live` kontrol portu | Operatör kipi |
| [tools/](simulator/tools/flight_tests.py) | Dış ölçüm betikleri (uçuş testleri, menzil taraması) | Ölçüm eklerken |
| [tests/](simulator/tests/test_skeleton.py) | Birim testleri | Değişikliğin testi |

## Ayarlar

| Ayar | Nerede | Ne yapar | Örnek |
|---|---|---|---|
| `world.duration_s` | scenario.yaml | Simülasyon süresi (sim saniyesi) | `duration_s: 700` |
| `world.sleep_s` | scenario.yaml | Her adımda gerçek saniye bekleme; 0 = beklemeden | `0.08` ≈ gerçek zaman |
| `world.physics_steps_per_tick` | scenario.yaml | Bir tick = N × 1/120 s (pozitif tam sayı) | `10` → tick = 1/12 s |
| `world.sensors` | scenario.yaml | `false`: düşman hep görünür; `true`: radar, notch, RWR | `sensors: true` |
| `connection.host/port` | scenario.yaml | TCP kontrolcülerinin bağlandığı adres | `port: 6000` |
| `agents.<id>.name/type/team` | scenario.yaml | Görünen ad, hesap profili, takım (`blue`/`red` benzersiz anahtar) | `name: KZL` |
| `agents.<id>.model` | scenario.yaml (isteğe bağlı) | Uçak profili: ad ya da .yaml yolu; yoksa `type`'ın küçük harflisi | `model: f16` |
| `agents.<id>.ammo` | scenario.yaml | `{füze profili: adet}`, slot sırası = yazım sırası | `aim120c5: 6` |
| `agents.<id>.throttle` | scenario.yaml | Başlangıç gazı, 0..0.5 normal, 0.5..1 art yakıcı | `0.45` |
| `agents.<id>.spawn` | scenario.yaml | `lat`, `long` (derece), `alt` (MSL m), `vel` (m/s), `heading` | `alt: 10000` |
| uçak → kontrolcü | [pilots.yaml](simulator/pilots.yaml) | Kısa yazım (`--controller` ile aynı) ya da uzun biçim `{type, factory, args}`; yazılmayan uçak `tcp`. Senaryodan ayrıdır | `red: pilot:pilot_v4.1` |
| `--name` | CLI | Kayıt klasörü adı (yoksa tarih-saat; aynı ad varsa hata) | `--name deneme1` |
| `--altitude`, `--throttle` | CLI | İki uçağın başlangıç irtifası (m) ve gazı | `--altitude 8000` |
| `--range` | CLI | Başlangıç mesafesi NM; red, blue'nun o kadar kuzeyine konur | `--range 30` |
| `--duration` | CLI | `world.duration_s` yerine | `--duration 150` |
| `--pilots DOSYA` | CLI | `simulator/pilots.yaml` yerine başka bir kontrolcü dosyası | `--pilots benim_pilotlarim.yaml` |
| `--controller UÇAK=TÜR` | CLI (tekrarlanır) | `pilots.yaml`'ın üstüne: `tcp`, `operator`, `pilot:<ad\|yol.yaml>` (pilot dosyası: `packages/bvr-pilots/pilotlar/<ad>.yaml`), `model:<yol.zip>`, `python:<modül:fonksiyon>` | `--controller blue=python:benim_pilot:fabrika` |
| `--port` | CLI | `connection.port` yerine (paralel sim için) | `--port 6150` |
| `--live`, `--control-port` | CLI | Gerçek zamanlı, duraklatılmış başlar; operatör portu (varsayılan 6001) | `--live` |
| `BVR_RECORDINGS` | ortam değişkeni | Kayıt kök klasörü (varsayılan: depo kökünde `recordings/`) | `$env:BVR_RECORDINGS="D:\kayitlar"` |
| Fizik sabitleri | [jsbsim_model.py](simulator/physics/jsbsim_model.py) başı | `PHYSICS_DT_S = 1/120` | değiştirmeyin |
| Uçuş kontrol sabitleri | [parameters.py](simulator/flight_control/parameters.py) | `DEFAULT_G_LIMIT`, `K_H`, `VZ_UP_MAX`... | `DEFAULT_G_LIMIT = 6.0` |
| `TRUTH_MODES`, `MAX_MESSAGE_BYTES` | sözleşmede: [controller.py](../bvr-protocol/bvr_protocol/controller.py), [message.py](../bvr-protocol/bvr_protocol/message.py) | `all/own`; satır başına en çok 1 MiB | |

CLI değerleri YAML'ın üstüne yazılır (`apply_arguments`). Birimler: konum derece, irtifa metre, hız m/s; **kayıtta** ft/kt.

## Sık yapılan değişiklikler

### 1. Senaryoyu değiştirmek
`scenario.yaml` düzenlenir; tek seferlik denemede CLI yeter (`--range`, `--altitude`, `--duration`).

```yaml
agents:
  red:
    ammo: {aim120c5: 4}        # füze sayısı
    spawn: {lat: 59.5, long: 18.0, alt: 8000, vel: 280, heading: 180}   # 30 NM kuzey, başka irtifa
world:
  duration_s: 300
```
- Mesafe = enlem farkı × 60 NM. Kalıcı olmayacaksa YAML yerine CLI kullanın (karakterizasyon varsayılanı değişmesin).
- Doğrulama: `validate_scenario` yalnız `world` alanlarına bakar; `ammo` hatası `build_missiles`'ta, bilinmeyen füze adı `load_missile`'de patlar.
- Yeni senaryo alanı eklerseniz `validate_scenario` ve okuyan kodu birlikte güncelleyin.

### 2. Kontrolcü bağlamak (`python:modül:fonksiyon`)
Fabrika `fabrika(uçak_id, senaryo, **args)` imzalı olur ve `Controller` döndürür (arayüz: [controller.py](../bvr-protocol/bvr_protocol/controller.py)).
Çalıştırılarak doğrulanmış minimal örnek:

```python
# benim_pilot.py  (PYTHONPATH'te olmalı)
from bvr_protocol.controller import Controller, ControllerInfo, ControllerOutput

class DuzUcus(Controller):
    def __init__(self, aircraft_id):
        self.aircraft_ids = (aircraft_id,)

    def start(self, hello, packets):                     # kanallar burada bildirilir
        kanal = dict(key="irtifa_m", type="number", unit="m", label="İrtifa", group="karar")
        return ControllerInfo(name="DuzUcus", kind="python", decision_every_ticks=12,
                              channels={self.aircraft_ids[0]: [kanal]})

    def decide(self, tick, time_s, packets):
        kin = packets[self.aircraft_ids[0]]["own"]["kinematics"]
        ucus = dict(mode="target", heading_deg=kin["yaw_deg"] % 360.0, altitude_m=kin["alt_m"], throttle=0.5)
        return {self.aircraft_ids[0]: ControllerOutput(flight=ucus, annotations=dict(irtifa_m=kin["alt_m"]))}

def fabrika(aircraft_id, scenario, **ayarlar):
    return DuzUcus(aircraft_id)
```
```powershell
$env:PYTHONPATH="."   # benim_pilot.py'nin klasörü
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --duration 5 --controller blue=python:benim_pilot:fabrika --controller red=python:benim_pilot:fabrika
```
Kalıcı yazmak için `simulator/pilots.yaml`'a (ya da `--pilots` ile verilen dosyaya): `blue: {type: python, factory: "benim_pilot:fabrika", args: {}}`, `red: tcp`.
Uzun biçimde `type` yalnız `tcp`, `operator`, `python` olabilir; `pilot:`, `model:`, `python:` kısa yazımdır (dosyada da geçer). Daha fazlası: [docs/rehberler/01_kendi_kontrolcun.md](../../docs/rehberler/01_kendi_kontrolcun.md), [examples/kendi_kontrolcum.py](../../examples/kendi_kontrolcum.py).

### 3. Kayda yeni sütun ya da kanal eklemek
- **Kontrolcü kanalı (annotation):** sim'e dokunmayın; kontrolcü `start`'ta kanalı bildirir, `decide`'da değeri verir (tarif 2). Kanal ilk satırdan sonra eklenemez; bildirilmezse ilk satırda türü değerden çıkarılır, sonradan gelen yeni anahtar hata verir ([recorder.py](simulator/recorder.py) `record_annotations`). Türler: [KAYIT_SPESIFIKASYONU_V1.md](../bvr-protocol/KAYIT_SPESIFIKASYONU_V1.md).
- **Uçak telemetri sütunu:** `recorder.py`'de `EXTRA_COLUMNS`'a `(sütun, JSBSim property, birim, çarpan)` ekleyin; sütun manifest'in `columns`'ına otomatik girer.
  ```python
  ("alpha_deg", "aero/alpha-deg", "deg", 1.0),
  ```
  Füze için `MISSILE_COLUMNS` (sütun, kaynak, birim) ve `_record_missile`'deki değer üretimi.
- Sütun eklemek eski kayıtları bozmaz ama karakterizasyon başvurusunu değiştirir (bkz. Doğrulama).

### 4. Uçak ya da füze eklemek, parametre değiştirmek
Profil üç yoldan verilir; hepsi senaryoda (`model:`, `ammo:`) ve `Sim`'de (`add_aircraft(model=)`, `add_missile()`) geçerlidir:

| Yol | Füze | Uçak |
|---|---|---|
| Paket içinde dosya | `data/missiles/<ad>.yaml` | `data/aircraft/<ad>.yaml` |
| Kendi klasöründe dosya | `add_missile("yol/fuzem.yaml")` | `add_aircraft("a", model="yol/ucagim.yaml")` |
| Koddan | `define_missile("ad", base="aim120c5", max_g=...)` | `define_aircraft("ad", base="f16", g_max=...)` |

Alanlar `MissileProfile` ve `AircraftProfile`'dadır ([data/__init__.py](simulator/data/__init__.py)); bilinmeyen alan ya da ad hata verir.
Senaryoda `model` yoksa `type`'ın küçük harflisi kullanılır (`F16` → `f16`).

**Yeni uçak:** JSBSim modeli `jsbsim_data/aircraft/<model>/` (ve `engine/`) altına konur ya da profilde `jsbsim_root` ile kendi klasörün
gösterilir. **Otopilot ayarı yapılmalı:** [parameters.py](simulator/flight_control/parameters.py) F-16'ya göredir; yeni uçağın farkları kendi profilinde
`control:` altında yazılır, F-16'nın değerleri değişmez. Ayar [flight_tests.py](simulator/tools/flight_tests.py)'deki senaryolarla ölçülür
(betik F-16 uçurur; `one_aircraft_scenario`'daki ajana `model` eklenir). Ayar yapılana kadar uçak `stick()` ile uçurulabilir.
Python pilotları ve C++ otopilotun menzil hesapları da F-16 ve AIM-120C içindir.

- F-16 aerodinamiği: `jsbsim_data/aircraft/f16/f16.xml`. Uçuş kontrolü: `flight_control/parameters.py`.
- **Değerlerin kaynağı:** yeni bir değer eklerken kaynağını satırın yanına yorum olarak yazın; mevcut kaynaklar [KAYNAKLAR.md](simulator/KAYNAKLAR.md)'de listelidir. Kaynağı olmayan ayarlar "geçici" diye işaretlenir. Mevcut AML kazançlarının bir kısmı eski F-4 ayarından geliyor ("geçici" notlu).

### 5. Tick ve karar sıklığı
- **Tick uzunluğu:** `world.physics_steps_per_tick` (tick = N/120 s). C++ otopilot ve RL kararları bu tick'e göre ayarlıdır; değiştirirseniz davranış değişir.
- **Karar sıklığı (kontrolcü başına):** `ControllerInfo.decision_every_ticks` (Python) ya da `hello_ack.decision_every_ticks` (TCP). Aradaki tick'lerde son uçuş komutu sürer. `Controller.decision_every_ticks = 1` olan sınıf (TCP geçidi) her tick çağrılır ve sıklığı kendi içinde yönetir.
- Fizik adımı (`PHYSICS_DT_S`) JSBSim XML'lerine ve AML'ye bağlıdır; dokunmayın.

### 6. Pakete yeni alan eklemek
`Simulation.packet()` (own/weapons/contacts...) → [message.schema.json](../bvr-protocol/bvr_protocol/schemas/v3/message.schema.json) → C++ `io/state_reader.hpp`. Sıra ve kurallar: [bvr-protocol rehberi](../bvr-protocol/GELISTIRME.md#mesaja-yeni-alan-eklemek).

### 7. Yeni CLI argümanı
`read_arguments` (argparse) + `apply_arguments` (senaryonun üstüne yaz). Yeni değer senaryoda yaşıyorsa `scenario.py` doğrulamasını da güncelleyin.

## Değiştirdikten sonra doğrulama

```powershell
.venv\Scripts\python.exe -m pytest packages\bvr-sim\simulator\tests -q       # birim testleri
.venv\Scripts\python.exe -m pytest packages\bvr-protocol\tests -q            # sim ↔ şema uyumu (port 6170)
.venv\Scripts\python.exe -m pytest tests\karakterizasyon -q                  # birkaç dakika; C++ main.exe gerekir
```
**Karakterizasyon testleri** ([tests/karakterizasyon](../../tests/karakterizasyon/uretim.py)) davranışın birebir aynı kaldığını sabitler: bir C++ koşusu (150 s, 30 NM) ve tohumlu RL bölümleri yeniden üretilir, `altin/` başvurusuyla satır satır karşılaştırılır (`created_at` hariç). Fark = davranış değişti.
- Amaç **davranışı korumaksa** (refactor, belge, yeni opsiyonel alan) test geçmeli; geçmiyorsa değişiklik istenmeden bir şey bozdu.
- Davranış **bilerek** değiştiyse (parametre, yeni kayıt sütunu, yeni mesaj alanı) başvuru yenilenir: `altin/` klasörünü yedeğe taşıyın (`kaydet.py` mevcut klasörün üstüne yazmaz), sonra `.venv\Scripts\python.exe tests\karakterizasyon\kaydet.py`. Değişen dosyaları (`git diff --stat`) gözden geçirip commit edin; beklemediğiniz bir fark varsa yenilemeyin, nedenini bulun.

## Dikkat

- **Protokol v3 ve kayıt v1 sözleşmedir.** `state`/`command` alanını kaldırmak ya da anlamını değiştirmek C++ otopilotu ([projects/otopilot-cpp](../../projects/otopilot-cpp/README.md) `io/`), [bvr-pilots](../bvr-pilots/README.md), RL ve görüntüleyiciyi kırar. Eklemek güvenlidir.
- Kaydedilmiş kayıtlar manifest'e güvenerek açılır; sütun/kanal adlarını değiştirmek eski kayıtları okunamaz yapmaz ama görüntüleyici panellerini boşaltır.
- Sim `bvr_sim` kodunda RL'ye doğrudan bağlı değildir (fabrikalar adla içe aktarılır, `STAGE_PILOT_FACTORY` vb.). Bu bağı koda gömmeyin.
- Sim çalışma zamanında mesajları şemayla doğrulamaz; doğrulama yalnız testtedir. Şemayı güncellemeyi unutmak sessiz kalır.
- Portlar: 6000 (kontrolcü), 6001 (operatör); paralel koşu için `--port`/`--control-port`. Çalışan bir kullanıcı sürecinin portunu kullanmayın.
- Aynı adlı kayıt klasörü varsa sim hata verir, üzerine yazmaz; denemelerde `--name` değiştirin.
- Karar mantığı, geometri ve hesaplama kodu bu pakette değil; "algoritma" değişikliği onay ister.
