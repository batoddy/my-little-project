# C++ otopilot: değiştirme ve yapılandırma rehberi

`main.exe` uçak başına bir TCP istemcisidir: sim'e bağlanır, protokol v3'ü konuşur
(`hello` → `hello_ack` → her karar anında `state` / `command` → `end`) ve bir uçağı kurallı durum makinesiyle (FSM) uçurur.
İki uçağı da C++ ile uçurmak için iki süreç çalışır. Sözleşme: [packages/bvr-protocol](../../packages/bvr-protocol/README.md)
(şema: `packages/bvr-protocol/bvr_protocol/schemas/v3/message.schema.json`).

```text
main.exe [--aircraft <id>] [IPv4] [port]      varsayılan: ilk boş uçak, 127.0.0.1, 6000
```

## Hangi katman ne zaman düzenlenir

Dosya düzeyinde harita: [README.md](README.md#dizin-haritası).

| Yol | Rol | Ne zaman düzenlenir |
|---|---|---|
| `main.cpp` | Komut satırı, bağlan, `hello`/`hello_ack`, `state`→`command` döngüsü | CLI seçeneği eklerken |
| **`io/` (protokol katmanı, uyarlanabilir)** | | |
| `io/messages.*` | `Message{kind, tick, data}` ve tek satır JSON kodlama (`MAX_MESSAGE_BYTES` 1 MiB) | Nadiren |
| `io/connection.*` | Winsock TCP, satır çerçeveleme | Taşıma değişirse |
| `io/state_reader.*` | `state`/`hello` JSON → `World`/`Aircraft` (m → ft, m/s → kt) | Sim'den yeni alan okurken |
| `io/command_writer.*` | `hello_ack` ve `command` JSON'u (karar sıklığı, `truth`, uçuş komutu, atış) | Komuta/`hello_ack`'e alan eklerken |
| `io/calculation_writer.*` | Hesapları `annotations` kanalı olarak yazar, kanal bildirimi | Görüntüleyicide yeni değer göstermek için |
| `io/console_log.*`, `io/roles.hpp` | Konsol çıktısı, rol yardımcıları | Nadiren |
| **Karar ve algoritma katmanları (taktiği belirler)** | | |
| `control/sim.*` | Adım sırası: oku → hesapla → karar → yaz | Akış değişirse |
| `control/fsm/` | `OtopilotFsm`, durumlar, geçiş kararları (`decisions_fsm`) | Taktik davranış |
| `control/conditions.*` | İsimli geçiş koşulları (`in_mar`, `enemy_aspect`...) | Yeni koşul |
| `control/maneuvers/` | Manevralar (her biri kendi `.hpp/.cpp`) | Yeni/değişen manevra |
| `control/operator/` | Görüntüleyiciden gelen operatör emri (`--live`) | Operatör kontrolü |
| `calculations/` | Saf hesaplar: geometri, dönüş, WEZ/NEZ/MAR, tehdit, TRADE | Yeni hesap |
| `model/` | Veri tipleri, `World::update` (hesap sırası), profiller | Yeni alan, profil verisi |
| `model/profiles/` | Uçak ve füze parametreleri (R_cold, Rmax uyumları, menzil) | Ölçülmüş veri geldiğinde |
| `common/` | Birim, açı, NED, formül yardımcıları | Nadiren |
| `olcumler/` | Profil katsayılarının ölçüm kaynağı (betik, csv, notlar) | Yeniden ölçüm |
| `tests/` | `maneuver_test.cpp` (CMake hedefi) | Test eklerken |
| `bridge/` | `otopilot_bridge.dll`'in C arayüzü (`Sim::start` / `Sim::step`'i sarar); Python: [packages/otopilot-bridge](../../packages/otopilot-bridge/README.md) | C arayüzü değişince: `OTP_API_VERSION` ve `native.py` `API_VERSION` birlikte artar |
| `third_party/nlohmann/` | JSON kütüphanesi | Dokunulmaz |

Kural: protokol ayrıntısı yalnız `io/` içinde kalır; `control/`, `calculations/` ve `model/` JSON bilmez
([KOD_STANDARTLARI.md](KOD_STANDARTLARI.md) bölüm 1).

## Derleme

Genel (herhangi bir g++ ve CMake, C++17, Winsock gerekir; çıktı `projects/otopilot-cpp/main.exe`):

```bash
cmake -S projects/otopilot-cpp -B projects/otopilot-cpp/build -G "MinGW Makefiles"
cmake --build projects/otopilot-cpp/build
```

Bu makinede (kullanıcı klasörünün yolu boşluklu olduğundan MinGW kısa yoldan çağrılır; bayraklar `build/CMakeCache.txt` ile doğrulandı):

```bash
T="C:/Users/PC_100~3/tools/mingw64"
cmake -S projects/otopilot-cpp -B projects/otopilot-cpp/build -G "MinGW Makefiles" \
      -DCMAKE_CXX_COMPILER=$T/bin/g++.exe -DCMAKE_MAKE_PROGRAM=$T/bin/mingw32-make.exe \
      -DCMAKE_AR=$T/bin/ar.exe -DCMAKE_LINKER=$T/bin/ld.exe \
      "-DCMAKE_CXX_FLAGS=-B$T/lib/ -B$T/x86_64-w64-mingw32/lib/"
cmake --build projects/otopilot-cpp/build
```

`build/` bir kez kurulunca yalnız `cmake --build` yeter. Hedefler: `core` (statik kütüphane), `main` (`main.exe`, proje köküne çıkar),
`otopilot_bridge` (`otopilot_bridge.dll`, proje köküne çıkar), `maneuver_test` (`build/maneuver_test.exe`). `core`'un kaynakları
`GLOB_RECURSE` ile toplanır (`CONFIGURE_DEPENDS`): yeni `.cpp` dosyasını CMake'e yazmak gerekmez. `bridge/` bilerek `core`'un dışındadır
(`main.cpp` gibi bir giriş noktası); kendi hedefinde yazılıdır. Derleme `-Wall -Wextra`, Release, `-static`'tir (MinGW çalışma zamanı exe'nin içinde).
Include yolları köke göredir: `#include "model/world.hpp"`.

## Ayarlar

| Ayar | Nerede | Not |
|---|---|---|
| Uçak seçimi `--aircraft <id>` | `main.cpp` | Verilmezse `hello.available`'ın ilki ([state_reader.cpp](io/state_reader.cpp) `choose_own_id`); yönettiğim uçak fighter, karşı takım hostile olur |
| Sunucu adresi ve portu | `main.cpp` konumsal argümanlar | Varsayılan `127.0.0.1` ve `6000`; sim tarafı `--port` ile (`packages/bvr-sim/simulator/main.py`) |
| Karar sıklığı, `truth`, kanal bildirimi, kontrolcü adı | `CommandWriter::write_hello_ack` ([command_writer.cpp](io/command_writer.cpp)) | `decision_every_ticks = 1`, `truth = "all"` (düşmanın paketi de okunur), `annotations[<uçak>].channels` |
| Her tick'te yazılan kanal değerleri | `CalculationWriter::write` / `channels` ([calculation_writer.cpp](io/calculation_writer.cpp)) | |
| Konsola durum satırı | `Sim::PRINT_LOG` ([control/sim.hpp](control/sim.hpp)) | `true`: saniyede bir satır (`ConsoleLog`); ayrıntılı inceleme kayıt CSV'lerinden |
| Uçak ve füze parametreleri | [model/profiles/](model/profiles) | `olcumler/` altındaki ölçümlere dayanır |

Komut satırından ya da ortamdan okunan başka ayar yoktur; yeni bir ayar için `main.cpp`'de argüman ayrıştırması eklenir.

**Verinin kaynağı:** uçak ve füze sayısal verisi (menzil, hız, katsayı) FlightGear/OPRF kaynaklarından ya da `olcumler/` ölçümlerinden gelir.
Yeni bir profil değeri eklerken kaynağını ya da ölçümünü yorumda belirtin.

## Sık yapılan değişiklikler

### 1. Sim'e yeni bir hesap göndermek (görüntüleyicide görünsün)

Kanal iki yerde tanımlanır ve anahtarlar aynı olmalıdır. Sütun sırası `channels()` sırasıdır; sütunlar her step aynı kalmalıdır.

1. Değeri hesapla: `calculations/` içine saf fonksiyon, sonucu `model/picture.hpp` (ya da `weapons.hpp`) alanına koy, `World::update` içinde doldur.
2. `CalculationWriter::to_json` içine değeri yaz (birim anahtar adının sonunda):
   ```cpp
   json["closure_time_s"] = picture.closure_time_s;   // yeni alan
   ```
3. `CalculationWriter::channels()` listesine bildirimi ekle (tür: `number`, `flag`, `text`, `json`, `ring`, `cone`):
   ```cpp
   channel("closure_time_s", "number", "Kapanma süresi", "angajman", "s"),
   ```
4. Derle, bir uçuş al; kayıtta `annotations/<uçak>.csv` içinde yeni sütun görünür ve görüntüleyici grubuna (`angajman`) koyar.
   Şema: [KAYIT_SPESIFIKASYONU_V1.md](../../packages/bvr-protocol/KAYIT_SPESIFIKASYONU_V1.md).

### 2. State mesajından yeni bir alan okumak

1. Alanın protokolde olduğunu şemada doğrula (`message.schema.json`, `state` altında `own`, `weapons`...). Yoksa önce şema ve sim değişir.
2. Alanı tutacak yeri aç (örn. `model/kinematics.hpp`: `double sideslip_deg = 0.0;   // derece | io/state_reader`).
3. `StateReader::read_kinematics` (ya da `read_packet`/`read_weapons`) içinde oku; tür her zaman açık yazılır (`JSON_USE_IMPLICIT_CONVERSIONS 0`):
   ```cpp
   kinematics.sideslip_deg = json.at("sideslip_deg").get<double>();   // derece
   ```
   Birim çevirisi (m → ft, m/s → kt) yalnız burada yapılır. Opsiyonel alan için `json.value("x", varsayılan)` kullan.

### 3. Komuta yeni bir alan eklemek

1. Önce şemaya (`command` / `flight`) ve sim'in komut işleyicisine (`packages/bvr-sim/simulator/`) ekle; C++ tek başına yetmez.
2. `model/flight_command.hpp` içine alan ve setter koy (setter değeri geçerli aralığa sıkıştırır).
3. `CommandWriter::to_json` içinde yaz, `isfinite` denetimini ekle:
   ```cpp
   json["speed_hold_kt"] = command.speed_hold_kt();   // kt, yoksa yazılmaz
   ```
4. Sim şemayla uyuşmayan komutu reddeder; `tests/karakterizasyon` ve `packages/bvr-protocol/tests` ile doğrula.

### 4. Karar sıklığını değiştirmek

`CommandWriter::write_hello_ack` içinde `data["decision_every_ticks"] = 1;` değerini artır. Sim yalnız `tick % N == 0` anlarında
`state` yollar; arada son komut sürer. Sayaç hesaplayan kod (örn. "5 s bekle") tick'e değil `world.sim_time_s`'ye dayanmalıdır.
Sıklık değişince uçuş farklılaşır: karakterizasyon altını bilerek yenilemek gerekir.

### 5. İki uçağı da C++ ile uçurmak

```bash
.venv/Scripts/python.exe packages/bvr-sim/simulator/main.py --name deneme --port 6000 --controller blue=tcp --controller red=tcp
# iki ayrı terminalde, sim "Kontrolc..." yazıp dinlemeye başlayınca:
projects/otopilot-cpp/main.exe --aircraft blue 127.0.0.1 6000
projects/otopilot-cpp/main.exe --aircraft red  127.0.0.1 6000
```

İki uçak da açıkça `tcp` istenir: varsayılan `pilots.yaml`'da red kurallı Python pilotudur (`pilot:pilot_v4.1`). Karşı taraf
başka tür olacaksa (`red=pilot:...`, `red=model:...`) yalnız `blue` süreci başlatılır.
Örnek orkestrasyon: [tests/karakterizasyon/uretim.py](../../tests/karakterizasyon/uretim.py) (`produce_cpp_run`). Port 6000/6001 başka bir sim
tarafından kullanılıyor olabilir; çakışmada `--port` değiştirilir.

### 6. Yeni test eklemek

Tek ikili vardır: `tests/maneuver_test.cpp` (kendi `require(...)` yardımcılarıyla, framework yok). Yeni bir kontrol bir `require`
satırı olarak oraya eklenir. Ayrı test dosyası için `CMakeLists.txt` sonuna iki satır:

```cmake
add_executable(yeni_test tests/yeni_test.cpp)
target_link_libraries(yeni_test core)
```

Çalıştırma: `projects/otopilot-cpp/build/yeni_test.exe` (sıfır olmayan çıkış kodu = başarısız).

## Değiştirdikten sonra doğrulama

```bash
export PATH="/c/Users/PC_100~3/tools/mingw64/bin:$PATH"          # çalışma zamanı DLL'leri / araçlar için
cmake --build projects/otopilot-cpp/build
projects/otopilot-cpp/build/maneuver_test.exe                       # "... checks passed."
.venv/Scripts/python.exe -m pytest tests/karakterizasyon -q         # C++ vs C++ uçuş birebir aynı kalmalı
```

Karakterizasyon testi sim + iki `main.exe` süreci başlatır ve kaydı `tests/karakterizasyon/altin` ile karşılaştırır. Değişiklik
**kasıtlı olarak** davranışı değiştiriyorsa fark gözden geçirilir ve altın dosya [kaydet.py](../../tests/karakterizasyon/kaydet.py) ile
yenilenir. Kasıtsız fark çıkarsa değişiklik hatalıdır. Protokol tarafı: `.venv/Scripts/python.exe -m pytest packages/bvr-protocol/tests -q`.

## Dikkat

- **Protokol uyumu:** `hello_ack.protocol` bugün `"3.0"` yazılır; Python doğrulayıcı `"3"` ailesini kabul eder
  (`PROTOCOL_VERSIONS`). Sürümü yalnız şema ve sim ile birlikte değiştir.
- `io/` dışında JSON, soket ya da metre/m/s birimi yok; iç birimler ft, NM, kt, s, derece.
- Kod kuralları: [KOD_STANDARTLARI.md](KOD_STANDARTLARI.md). Özet: kod İngilizce, yorum Türkçe ve **satır sonunda** `//`; açıklayıcı isimler
  (birim son ek: `_nm`, `_kt`, `_deg`); hesap fonksiyonları saf (`calculations/` yazmaz); olmayabilen sayı `std::optional`,
  sentinel değer yok; `using namespace` yok; koşul/geçiş mantığı `control/`'da, hesap sırası yalnız `World::update`'te.
- Algoritma dosyalarını (`calculations/`, `control/fsm/`, profiller) amaçsız refactor etme; davranış değişimi altın dosya farkı olarak görünür.
- Hazır belgeler: [README.md](README.md) (çalıştırma, dosya haritası, birimler, manevra/koşul/atış örnekleri),
  karar akışı [control/fsm/fsm_kararlar.txt](control/fsm/fsm_kararlar.txt).
