# BVR Fight Project (`workspace-sade`)

İki uçağın görüş ötesi (BVR) hava muharebesi için sadeleştirilmiş minimum çalışma alanı:

- **Simülatör (`packages/bvr-sim`):** JSBSim F-16 + 10 NM aktif arayıcılı AIM-120C
- **Protokol (`packages/bvr-protocol`):** Mesaj protokolü v3 ve kayıt spesifikasyonu v1 şemaları
- **Python Pilotları (`packages/bvr-pilots`):** Aktif kurallı pilotlar (`pilot_v4.1`, `pilot_temel`) ve canlı operatör kontrolcüsü
- **RL Çerçevesi (`projects/bvr-rl`):** 3-kafalı PPO (`turns`: `9` dönüş × `3` itki × `2` maskeli ateş), **80 girdili `bvr-gozlem-3`**, `+5 / -5 / -1` + kademeli ıska iadesi, 6 aşamalı müfredat
- **C++ Otopilot (`projects/otopilot-cpp`):** TCP protokol v3 ile bağlanan kurallı FSM otopilot
- **C++ Köprüsü (`packages/otopilot-bridge`):** C++ otopilotu TCP yerine süreç içinde (`otopilot_bridge.dll` + `ctypes`) çalıştıran adaptör
- **Görüntüleyici (`BVR-Viewer`):** 2D/3D uçuş kayıt oynatıcı (3-kafalı ajan dağılım desteği) ve canlı operatör paneli

---

## 1. Sıfırdan Yeni Bilgisayarda Kurulum (Adım Adım)

### Gereksinimler

- **Python 3.11** *(64-bit, `python --version` ile doğrula; kurarken "Add Python to PATH" işaretli olsun)*
- *(Yalnız C++ otopilotu derleyeceksen)* **CMake ≥ 3.20** ve **MinGW-w64 (`g++`, C++17)**

> **İpucu:** Klasörü Türkçe karakter ve boşluk olmayan bir yola (ör. `C:\dev\workspace-sade`) koyup PowerShell'i bu klasörün içinde açman özellikle C++ derlemesinde sorun yaşamamanı sağlar.

### Adım 1 — Sanal Ortam (`.venv`) Oluştur

```powershell
python -m venv .venv
```

*(Birden fazla Python sürümü varsa `py -3.11 -m venv .venv` kullan.)*

### Adım 2 — Bağımlılıkları Yükle

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Adım 3 — Yerel Paketleri Düzenlenebilir (`-e`) Olarak Kur

Bu adım **zorunludur**; simülatör, pilotlar, protokol ve RL birbirini bu paketlerden görür ve `pilotlar/*.yaml` klasörü doğrudan kaynaktan okunur:

```powershell
foreach ($p in "packages\bvr-protocol","packages\bvr-pilots","packages\bvr-sim","packages\otopilot-bridge","projects\bvr-rl") {
    .venv\Scripts\python.exe -m pip install --no-deps -e $p
}
```

### Adım 4 — Kurulumu Doğrula (Hızlı Test)

```powershell
.venv\Scripts\python.exe -m pytest packages\bvr-protocol\tests packages\bvr-sim\simulator\tests packages\otopilot-bridge\tests -q
```

`otopilot-bridge` testleri C++'ın derlenmiş olmasını ister (`projects/otopilot-cpp/GELISTIRME.md`, Derleme); derlenmemişse atlanır.

RL ortamının da sorunsuz açıldığını tek satırda test et:

```powershell
.venv\Scripts\python.exe -c "from otopilot_agent.settings import load_common; from otopilot_agent.env.combat_env import CombatEnv; e = CombatEnv(load_common(), '1_atis'); o, _ = e.reset(seed=0); print('OK obs:', o.shape, 'act:', e.action_space.nvec)"
```

Beklenen çıktı: `OK obs: (80,) act: [9 3 2]`

### Adım 5 *(İsteğe Bağlı)* — C++ Otopilotu Derle

Yalnızca C++ otopilotu çalıştıracaksan gerekir (TCP ile `--controller blue=tcp` ya da süreç içi köprüyle `blue=python:otopilot_bridge.controller:cpp_controller`):

```powershell
cmake -S projects\otopilot-cpp -B projects\otopilot-cpp\build -G "MinGW Makefiles"
cmake --build projects\otopilot-cpp\build
```

Çıktılar: `projects\otopilot-cpp\main.exe` (TCP istemcisi) ve `projects\otopilot-cpp\otopilot_bridge.dll` (süreç içi köprü) *(boşluklu klasör yolu / özel MinGW kurulumu için bkz. [projects/otopilot-cpp/GELISTIRME.md](projects/otopilot-cpp/GELISTIRME.md)).*

---

## 2. Çalıştırma Komutları

Tüm komutlar **depo kökünden (`workspace-sade\`)** çalıştırılır. Kayıtlar otomatik olarak `recordings\` altına düşer.

### A) RL Eğitimi Başlatma

6 aşamalı müfredat (`1_atis` → `3_savunma` → `4_bvr_temel` → `6_normal_dusman` → `7_normal_dusman_genel` → `8_self_play`):

```powershell
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\run.py ilk_deney
```

- Çıktılar: `recordings\agent\ilk_deney\<aşama>\` (`modeller\best_model.zip`, `final_model.zip`, `ucuslar\`, `rapor.html`, `tensorboard\`).
- Başlangıç modeli veya aşama listesini değiştirmek için: [projects/bvr-rl/otopilot_agent/run.py](projects/bvr-rl/otopilot_agent/run.py).
- **TensorBoard ile canlı izleme** *(ikinci terminal)*:
  ```powershell
  .venv\Scripts\tensorboard.exe --logdir recordings\agent
  ```

### B) Eğitilmiş Modeli Değerlendirme (`eval.py`)

```powershell
# 18 sabit hedef uçuşunda (target_exam.yaml) değerlendir
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval.py recordings\agent\ilk_deney\7_normal_dusman_genel\modeller\best_model.zip --mode target --red pilot_v4.1

# 24 bağımsız test uçuşunda değerlendir
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval.py recordings\agent\ilk_deney\7_normal_dusman_genel\modeller\best_model.zip --mode test --red pilot_v4.1

# Model vs Model değerlendirme
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval.py <model1.zip> --red model:<model2.zip>
```

### C) Simülatörde Tek Uçuş (Model, Kurallı Pilot, C++, Operatör)

```powershell
# 1) RL modeli vs kurallı pilot (pilot_v4.1)
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name rl_vs_pilot --controller blue=model:<model.zip> --controller red=pilot:pilot_v4.1

# 2) RL modeli vs RL modeli
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name rl_vs_rl --controller blue=model:<model1.zip> --controller red=model:<model2.zip>

# 3) RL modeli vs C++ otopilot (2 terminal gerekir)
# Terminal 1:
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name rl_vs_cpp --controller blue=model:<model.zip> --controller red=tcp
# Terminal 2:
projects\otopilot-cpp\main.exe --aircraft red

# 4) C++ vs C++ (3 terminal gerekir)
# Terminal 1:
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name cpp_vs_cpp --range 30 --controller blue=tcp --controller red=tcp
# Terminal 2:
projects\otopilot-cpp\main.exe --aircraft blue
# Terminal 3:
projects\otopilot-cpp\main.exe --aircraft red

# 3b ve 4b) Aynısı süreç içi C++ köprüsüyle (tek terminal; main.exe gerekmez, kararlar TCP ile birebir aynı)
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name rl_vs_cpp --controller blue=model:<model.zip> --controller red=python:otopilot_bridge.controller:cpp_controller
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name cpp_vs_cpp --range 30 --controller blue=python:otopilot_bridge.controller:cpp_controller --controller red=python:otopilot_bridge.controller:cpp_controller

# 5) İnsan operatör (mavi) vs kurallı pilot (kırmızı)
# Terminal 1:
.venv\Scripts\python.exe BVR-Viewer\viewer.py --mode control
# Terminal 2:
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --live --controller blue=operator --controller red=pilot:pilot_v4.1
```

### D) Uçuş Kayıtlarını Görüntüleme (`BVR-Viewer`)

```powershell
.venv\Scripts\python.exe BVR-Viewer\viewer.py --recording recordings
```

Tarayıcıda **`http://127.0.0.1:8765`** adresini aç.

---

## 3. Klasör Düzeni ve Önemli Belgeler

| Yol                                                                                               | Açıklama                                                                                                                |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| [projects/bvr-rl/KOD_HARITASI.md](projects/bvr-rl/KOD_HARITASI.md)                                 | Ödül, MLP/PPO, girdi ve çıktının kodda tam olarak nerede ayarlandığı                                             |
| [projects/bvr-rl/otopilot_agent/AJAN_REFERANS.md](projects/bvr-rl/otopilot_agent/AJAN_REFERANS.md) | 80 girdinin tek tek indeksi/ölçeği, `9×3×2` eylem uzayı, 15 kalemli ödül havuzu ve müfredat tablosu            |
| [projects/bvr-rl/otopilot_agent/KIRMIZI_PILOT.md](projects/bvr-rl/otopilot_agent/KIRMIZI_PILOT.md) | Kırmızı kurallı pilotların manevra ve atış kuralları                                                              |
| [packages/bvr-sim/simulator/README.md](packages/bvr-sim/simulator/README.md)                       | Simülatör CLI seçenekleri ve Python API                                                                                |
| [packages/bvr-pilots/README.md](packages/bvr-pilots/README.md)                                     | Python pilot kütüphanesi ve [pilot dosyaları](packages/bvr-pilots/pilotlar/README.md) (`pilot_v4.1`, `pilot_temel`) |
| [packages/bvr-protocol/README.md](packages/bvr-protocol/README.md)                                 | Protokol v3 ve kayıt spesifikasyonu v1                                                                                   |
| [BVR-Viewer/README.md](BVR-Viewer/README.md)                                                       | Görüntüleyici kullanımı                                                                                              |
| [projects/otopilot-cpp/README.md](projects/otopilot-cpp/README.md)                                 | C++ otopilot mimarisi                                                                                                     |
| [packages/otopilot-bridge/README.md](packages/otopilot-bridge/README.md)                           | C++ otopilotu süreç içinde kullanmak: sim, Python betiği, oturumsuz (taklit verisi, gölge mod)                             |

---

## 4. Sık Karşılaşılan Sorunlar

- **`ModuleNotFoundError: No module named 'simulator'` / `'bvr_pilots'` / `'otopilot_agent'`:** Adım 3'teki editable (`pip install --no-deps -e`) kurulumunu `.venv\Scripts\python.exe` ile tekrar çalıştır ve komutları daima `.venv\Scripts\python.exe` üzerinden çağır.
- **Paralel eğitimde Windows çekirdek sayısı (`n_envs`):** `projects\bvr-rl\otopilot_agent\common.yaml` içindeki `n_envs: 14` değeri bilgisayarındaki fiziksel/mantıksal çekirdek sayısından büyükse kendi işlemcine göre düşür (ör. `8` veya `6`).
- **Eski modellerin yüklenmemesi:** Bu çalışma alanı temiz **80 girdili (`bvr-gozlem-3`)** ve **3-kafalı (`9×3×2`)** yapıdadır; farklı girdi boyutlu eski modeller açılmaz.
