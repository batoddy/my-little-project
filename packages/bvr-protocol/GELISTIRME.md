# bvr-protocol: değiştirme ve yapılandırma rehberi

`bvr-protocol` projenin **sözleşmesidir**: protokol v3 mesaj şeması, kayıt spesifikasyonu v1 (manifest + kanal şeması), manevra
kataloğu ve Python `Controller` arayüzü. İçeriğin tanıtımı için [README.md](README.md), kayıt biçimi için
[KAYIT_SPESIFIKASYONU_V1.md](KAYIT_SPESIFIKASYONU_V1.md).

Sorumluluğu **dışında**: simülasyon, karar mantığı, kaydı yazmak ya da göstermek. Pakette iş mantığı yoktur; yalnız
şemalar, sabitler ve ince doğrulayıcılar. Şemalar dilden bağımsızdır: C++ otopilot aynı sözleşmeye `io/` katmanıyla uyar.

## Dizin haritası

| Yol (`bvr_protocol/` altında) | Ne yapar | Ne zaman düzenlenir |
|---|---|---|
| [schemas/v3/message.schema.json](bvr_protocol/schemas/v3/message.schema.json) | Mesajlar: `hello`, `hello_ack`, `state`, `command`, `end` ve `$defs` (`packet`, `own`, `weapon`, `contact`, `warning`, `event`, `flight`...) | Mesaja alan, olay ya da uçuş kipi eklerken |
| [schemas/recording-v1/manifest.schema.json](bvr_protocol/schemas/recording-v1/manifest.schema.json) | `manifest.json` şeması (nesneler, kontrolcüler, kanallar, dosyalar) | Manifest'e alan eklerken |
| [schemas/recording-v1/channel.schema.json](bvr_protocol/schemas/recording-v1/channel.schema.json) | Bir kanalın tanımı (`key`, `type`, `label`, `group`, `unit`, `options`...) | Kanal özelliği eklerken |
| [catalogs/bvr-maneuvers-1.json](bvr_protocol/catalogs/bvr-maneuvers-1.json) | Manevra adları ve parametreleri | Yeni manevra adı |
| [\_\_init__.py](bvr_protocol/__init__.py) | `message_errors`, `validate_message`, `PROTOCOL_VERSIONS` | Yeni protokol sürümü |
| [recording.py](bvr_protocol/recording.py) | Klasör düzeni, `CHANNEL_TYPES`, `channel_columns`, `manifest_errors`, `FORMAT_VERSION` | Yeni kanal türü, dosya adı kuralı |
| [message.py](bvr_protocol/message.py) | Mesaj zarfı `Message` (`kind`, `tick`, `data`; `encode` / `decode`), `MAX_MESSAGE_BYTES` | Zarf kuralı değişirken (nadir) |
| [controller.py](bvr_protocol/controller.py) | `Controller`, `ControllerInfo`, `ControllerOutput`, `PROTOCOL_VERSION = "3.0"`; kabul kuralları `read_hello_ack` → `HelloAck`, `read_command` → `{uçak id: ControllerOutput}`, `TRUTH_MODES` | Python arayüzünü ya da hello_ack / command kurallarını değiştirirken |
| [channels.py](bvr_protocol/channels.py) | Bildirilmemiş kanalın türünü değerden çıkarma (yedek) | Yalnız eski kayıt uyumu |
| [tests/test_uyum_v3.py](tests/test_uyum_v3.py) | Gerçek sime bağlanan istemci; her mesaj şemayla doğrulanır | Yeni mesaj/alan için |
| [tests/test_kontrolcu_sozlesmesi.py](tests/test_kontrolcu_sozlesmesi.py) | Zarf ve kabul kuralları, ret durumları dahil (sim'siz) | Kabul kuralı değişince |

## Ayarlar

Pakette çalışma zamanı ayarı (YAML, CLI, ortam değişkeni) yoktur; "ayar" sabitlerdir:

| Ayar | Nerede | Ne yapar | Örnek |
|---|---|---|---|
| `PROTOCOL_VERSION` | [controller.py](bvr_protocol/controller.py) | Sim'in `hello`'da bildirdiği sürüm (`"3.0"`) | `"3.0"` |
| `PROTOCOL_VERSIONS` | [\_\_init__.py](bvr_protocol/__init__.py) | Şeması paketlenmiş ana sürümler; `message_errors(m, version="3")` | `("3",)` |
| `TRUTH_MODES` | [controller.py](bvr_protocol/controller.py) | `hello_ack.truth`'un kabul edilen değerleri | `("all", "own")` |
| `MAX_MESSAGE_BYTES` | [message.py](bvr_protocol/message.py) | Bir mesaj satırının en büyük boyu (satır sonu dahil) | `1024 * 1024` |
| `protocol` `const` | message.schema.json (`hello`, `hello_ack`) | Mesajdaki sürüm değeri | `{"const": "3.0"}` |
| `FORMAT_VERSION` | [recording.py](bvr_protocol/recording.py) | Kayıt biçim sürümü; manifest şemasında `const: "1.0"` | `"1.0"` |
| `is_v1_manifest` | recording.py | `format == "bvr-recording"` ve sürüm `1.` ile başlıyor | |
| `CHANNEL_TYPES` | recording.py | Bilinen kanal türleri | `("text", "number", ... "json")` |
| `COLUMNLESS_CHANNEL_TYPES` | recording.py | Kendi CSV sütunu olmayan türler (`cone`, `line`) | |
| `UNIT_SUFFIXES`, `KNOWN_LABELS` | channels.py | Yedek tür çıkarımı: `_nm`→NM, `_kt`→kt ... | |
| Dosya adı sabitleri | recording.py | `MANIFEST_FILE`, `EVENTS_FILE`, `OBJECTS_DIRECTORY`, `ANNOTATIONS_DIRECTORY`, `TIME_COLUMN` | `time_s` |
| `BVR_RECORDINGS` | ortam değişkeni | Bu paketin değil, [sim](../bvr-sim/GELISTIRME.md)'in kayıt kökü | |

Kural alanları (aralıklar, zorunluluklar) şemadadır; örn. `flight.throttle` 0..1, `g_limit` 1.5..9 ya da `null`,
`direct` kipinde `g` -4..9. `description` alanları Türkçe açıklar; şema değiştirirken açıklamayı da güncelleyin.

## Sık yapılan değişiklikler

### Mesaja yeni alan eklemek
Şemalarda `additionalProperties: false` vardır: şemaya eklenmeyen alan doğrulamada reddedilir (doğrulandı:
`'yeni_alan' was unexpected`). Sim çalışma zamanında doğrulamaz, doğrulama testtedir.

1. **Şema:** [message.schema.json](bvr_protocol/schemas/v3/message.schema.json) `$defs` içinde ilgili tanıma `properties`'e ekleyin; açıklama yazın.
   **Zorunlu (`required`) yapmayın**: mevcut istemciler (C++, Python pilotları) alanı bilmez ve kırılır. Yeni alan isteğe bağlı olsun.
   ```json
   "own": { "properties": { "...": "...", "oil_pressure_psi": {"type": "number", "minimum": 0,
            "description": "Yağ basıncı (örnek)."} } }
   ```
2. **Sim tarafı:** üretici `Simulation.packet()` ([simulation.py](../bvr-sim/simulator/simulation.py)); komut yönünde `read_command` ([controller.py](bvr_protocol/controller.py); TCP geçidi ve süreç içi kontrolcüler ortak kullanır) ve `Session`.
3. **İstemci tarafı:** C++ için `projects/otopilot-cpp/io/state_reader.hpp` / `command_writer.hpp`; Python için pilotlar paketten doğrudan sözlükten okur.
4. Doğrulayın: `message_errors(mesaj)` boş dönmeli. Örnek:
   ```python
   from bvr_protocol import message_errors
   message_errors(dict(kind="command", tick=1, data=dict(aircraft=[dict(id="blue",
       flight=dict(mode="target", heading_deg=90, altitude_m=9000, throttle=0.5))])))   # → []
   ```
5. Testi [test_uyum_v3.py](tests/test_uyum_v3.py) kapsıyorsa (istemci yeni alanı gönderecekse) oraya ekleyin.

Yeni **olay türü**: `$defs.event`'e (`oneOf` içinde) ekleyin; kayıtta `events.jsonl`'ye aynen yazılır, [KAYIT_SPESIFIKASYONU_V1.md](KAYIT_SPESIFIKASYONU_V1.md) olaylar bölümünü güncelleyin.

### Yeni kanal türü / kanal tanımı
Kanal, kontrolcünün kayda yazdırdığı bir değerdir; kontrolcü onu `ControllerInfo.channels` (Python) ya da `hello_ack.annotations` (TCP) ile bildirir.
```python
dict(key="fire_ring_nm", type="ring", unit="NM", center="self", style="atış", label="Atış menzili", group="geometri")
```
- **Mevcut türle yeni kanal:** yalnız kontrolcüde bildirim; pakette değişiklik gerekmez.
- **Yeni tür** (ör. `heatmap`):
  1. `CHANNEL_TYPES`'a ekleyin ([recording.py](bvr_protocol/recording.py)); CSV sütunu yoksa `COLUMNLESS_CHANNEL_TYPES`'a, çok sütunluysa `channel_columns`'a kural.
  2. Gerekli özelliği [channel.schema.json](bvr_protocol/schemas/recording-v1/channel.schema.json)'a ekleyin; zorunluluk `allOf` içinde `if type == ... then required` biçimindedir (`distribution`→`options`, `cone`→`range_key`+`half_angle_key`, `maneuver`→`catalog`).
  3. [KAYIT_SPESIFIKASYONU_V1.md](KAYIT_SPESIFIKASYONU_V1.md) tür tablosuna satır.
  4. Görüntüleyici bilinmeyen türü **ham değer** gösterir, kırılmaz; özel görünüm için [BVR-Viewer](../../BVR-Viewer/README.md)'a ayrıca yazılır.
  5. Kaydeden taraf `Recorder.record_annotations` ([recorder.py](../bvr-sim/simulator/recorder.py)): yeni türün değerini CSV hücresine çeviren dalı (`distribution`, `json` gibi) gerekiyorsa orada ekleyin.
- Bildirilmemiş bir anahtar yazılırsa ilk satırda türü `infer_channel` ile değerden çıkarılır (yedek); kontrolcüler bildirmeli.

### Kayıt manifest'ine alan eklemek
1. Üreten: `Recorder._write_manifest` ([recorder.py](../bvr-sim/simulator/recorder.py)).
2. [manifest.schema.json](bvr_protocol/schemas/recording-v1/manifest.schema.json): kök düzeyde `additionalProperties` kapalı değildir, yeni **isteğe bağlı** alan eklenebilir (`properties`'e yazın, `required`'a **koymayın**). `objects`, `annotation_file` içi ise `additionalProperties: false`: orada şemaya eklemek şart.
3. Okuyan: [BVR-Viewer](../../BVR-Viewer/README.md) `recordings.py` alanı yoksa varsayılan kullanmalı (eski kayıtlarda yok).
4. Spesifikasyon belgesini güncelleyin. Denetim: `manifest_errors(manifest)` boş dönmeli.

### Protokol sürümü artırma kuralları
| Değişiklik | Sürüm | Not |
|---|---|---|
| İsteğe bağlı alan/olay ekleme, açıklama düzeltme | **aynı** (`3.0`) | Eski istemci alanı yok sayar, yeni alan yoksa varsayılan |
| Alanı zorunlu yapma, kaldırma, anlamını/birimini değiştirme, mesaj akışını değiştirme | **yeni ana sürüm** (`4`) | Eski istemci kırılır |
Yeni ana sürüm için: `schemas/v4/message.schema.json` oluşturun (v3'ü silmeyin), `PROTOCOL_VERSIONS`'a `"4"` ekleyin, `PROTOCOL_VERSION`
ve `hello`/`hello_ack` `const`'larını güncelleyin; uyumluluk kararını (v3 istemcisini hâlâ kabul edecek mi) `read_hello_ack`'a ([controller.py](bvr_protocol/controller.py)) yazın;
C++ ve pilotları birlikte güncelleyin; karakterizasyon başvurusunu yenileyin.
Kayıt biçimi için aynı kural: `FORMAT_VERSION` ve manifest `format_version` `const`'u. Uyumlu eklemelerde `1.1` mümkündür
(`is_v1_manifest` `1.` önekini kabul eder) ama manifest şemasındaki `const: "1.0"` da gevşetilmelidir; uyumsuzsa `2.0` ve ayrı şema klasörü.

### Manevra kataloğunu güncellemek
[bvr-maneuvers-1.json](bvr_protocol/catalogs/bvr-maneuvers-1.json): `maneuvers` listesine `{name, label, description, parameters}` ekleyin; `parameters` değerleri seçenek listesi ya da `"number"`.
```json
{"name": "split_s", "label": "Split-S", "description": "Yarım içe dönüşle alçalarak ters yön.", "parameters": {}}
```
- **Ad ekleme** güvenlidir (aynı katalog adı `bvr-maneuvers-1`). Ad değiştirmek/silmek kataloğu kullanan kayıtları, C++ ve pilotları kırar: bunun için yeni katalog (`bvr-maneuvers-2.json`) açın ve kanalın `catalog` alanında adını verin.
- Katalog yalnız adları bildirir; manevranın nasıl uçulduğu pilot kodundadır ([bvr-pilots](../bvr-pilots/README.md), C++).

## Değiştirdikten sonra doğrulama

```powershell
.venv\Scripts\python.exe -m pytest packages\bvr-protocol\tests -q      # şema + gerçek sim uyumu (port 6170)
.venv\Scripts\python.exe -m pytest BVR-Viewer\tests packages\bvr-sim\simulator\tests -q
.venv\Scripts\python.exe -m pytest tests\karakterizasyon -q            # birkaç dakika, C++ main.exe gerekir
```
Karakterizasyon testleri sim'in kaydını (manifest dahil) ve RL bölümlerini `tests/karakterizasyon/altin/` ile **birebir** karşılaştırır.
Manifest'e alan eklemek ya da sütun/kanal değiştirmek bu fark yüzünden testi kırar: bu beklenen bir değişiklikse başvuruyu yenileyin
(`altin/` klasörünü yedeğe taşıyın; `kaydet.py` mevcut klasörün üstüne yazmaz; sonra `.venv\Scripts\python.exe tests\karakterizasyon\kaydet.py`).
Ayrıntı: [sim rehberi](../bvr-sim/GELISTIRME.md#değiştirdikten-sonra-doğrulama). Şema değişikliğinde C++ tarafı için
`projects/otopilot-cpp` derlenip aynı testle denenmelidir.

## Dikkat

- **Geriye uyum:** bu paketi dört kod tabanı okur (sim, pilotlar, görüntüleyici, C++ `io/`) ve diskteki eski kayıtlar. Zorunlu alan eklemek, ad değiştirmek, tür daraltmak hepsini kırar.
- Şema değişince **önce** şema + test, sonra üretici (sim) ve okuyucular güncellenir; sim çalışma zamanında doğrulamadığı için uyumsuzluk sessiz kalabilir.
- Pakete iş mantığı koymayın; hesaplar [bvr-pilots](../bvr-pilots/README.md) ya da sim'dedir.
- `controller.py`'deki arayüz imzaları (`start`, `decide`, `observe`, `finish`) sim, pilotlar ve RL tarafından kullanılır; imza değişimi hepsini etkiler.
- Mevcut manevra adlarını ve kanal türü adlarını yeniden adlandırmayın; eski kayıtların açılması bunlara bağlıdır.
