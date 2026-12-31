# BVR Fight Project (`workspace-sade`)

İki uçağın görüş ötesi (BVR) hava muharebesi için sadeleştirilmiş çalışma alanı:

- **Simülatör (`packages/bvr-sim`):** JSBSim F-16 + 10 NM aktif arayıcılı AIM-120C
- **Protokol (`packages/bvr-protocol`):** Mesaj protokolü v3 ve kayıt spesifikasyonu v1 şemaları
- **Python Pilotları (`packages/bvr-pilots`):** Kurallı pilotlar (`pilot_v4.1`, `pilot_temel`) ve canlı operatör kontrolcüsü
- **Çoklu C++ Otopilot (`projects/otopilot_cpp_multi_pilot`):** 6 farklı BVR arketipi (`standart_skate`, `kisa_skate`, `banzai`, `uzun_skate`, `flank_notcher`, `tuzak_kacan`), 2D/3D zarf ve süreç içi `otopilot_bridge.dll` köprüsü
- **RL Çerçevesi (`projects/bvr-rl`):** `ajan_v5` — **129 ham girdili `tam-1` + Attention Pooling (`109`)**, 3-kafalı maskeli PPO (`9` dönüş × `3` itki × `2` ateş), BC → Kritik Isıtma → KL-Çapalı PFSP + 18 IOSM + 6 C++ hattı
- **Görüntüleyici (`BVR-Viewer`):** 2D/3D uçuş kayıt oynatıcı (`"Ajan"` karar paneli desteği) ve canlı operatör paneli

---

## 1. Sıfırdan Yeni Bilgisayarda Kurulum (Adım Adım)

### Gereksinimler

- **Python 3.11** *(64-bit, `python --version` ile doğrula; kurarken "Add Python to PATH" işaretli olsun)*
- **CMake ≥ 3.20** ve **MinGW-w64 (`g++`, C++17)** *(**opsiyonel** — statik derlenmiş `otopilot_bridge.dll` ve `main.exe` repoda hazır gelir; yalnızca C++ kodunu değiştirirsen gerekir)*

> **İpucu:** Klasörü Türkçe karakter ve boşluk olmayan bir yola (ör. `C:\dev\workspace-sade`) koyman C++ derlemesinde sorun yaşamamanı sağlar.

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

```powershell
foreach ($p in "packages\bvr-protocol","packages\bvr-pilots","packages\bvr-sim","packages\otopilot-bridge","projects\bvr-rl") {
    .venv\Scripts\python.exe -m pip install --no-deps -e $p
}
```

### Adım 4 — Çoklu C++ Otopilot (Hazır Derlenmiş `.dll`/`.exe` veya Sıfırdan Derleme)

#### Seçenek A — Derlenmiş Hazır `.exe` ve `.dll`'leri Kullan (**CMake/MinGW gerekmez**)

`projects\otopilot_cpp_multi_pilot\otopilot_bridge.dll` ve `main.exe` statik (`-static`) derlenmiş olarak Git'te hazırdır. Yeni bilgisayarda derleme yapmadan doğrudan çalışıp çalışmadığını doğrulayıp **Adım 5**'e geçebilirsin:

```powershell
# 1) Hazır main.exe kontrolü (6 pilot listelenmeli)
& projects\otopilot_cpp_multi_pilot\main.exe --list-presets

# 2) Hazır otopilot_bridge.dll'in Python tarafından yüklendiğini doğrula
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'projects/otopilot_cpp_multi_pilot/python'); from multi_pilot_controller import MultiPilotController; c = MultiPilotController('blue', preset='standart_skate', is_2d=True); print('DLL OK:', c.preset)"
```

#### Seçenek B — C++ Kodunu Değiştirdiysen Yeniden Derle (CMake + MinGW)

```powershell
cmake -S projects\otopilot_cpp_multi_pilot -B projects\otopilot_cpp_multi_pilot\build -G "MinGW Makefiles"
cmake --build projects\otopilot_cpp_multi_pilot\build -j
```

*(Klasör yolunda veya MinGW yolunda boşluk varsa 8.3 kısa yol kullan: `$T = "C:/Users/<kisa_ad>/tools/mingw64"; $env:PATH = "$T/bin;" + $env:PATH`)*

Derleme sonrası doğrulama:

```powershell
& projects\otopilot_cpp_multi_pilot\build\maneuver_test.exe
& projects\otopilot_cpp_multi_pilot\main.exe --list-presets
```

### Adım 5 — Kurulumu Doğrula (`pytest`)

```powershell
.venv\Scripts\python.exe -m pytest projects\bvr-rl\tests\test_v5_core.py -v
```

Beklenen çıktı: **`7 passed`** (`tam-1` gözlem, Attention Pooling, tetik maskesi, PBRS + Pitbull/Zikzak ödülü, BC, `V5CombatEnv` + `KLAnchoredPPO`, Elo).

---

## 2. `ajan_v5` Çalıştırma Komutları

Tüm komutlar **depo kökünden (`workspace-sade\`)** çalıştırılır. Ayrıntılı adım adım sıra için: [ajanlar/ajan_v5/KOMUTLAR.md](ajanlar/ajan_v5/KOMUTLAR.md).

### A) PPO Eğitimi (Sıfırdan veya Checkpoint'ten Devam)

```powershell
# Sıfırdan (50k Kritik Ön-Isıtma + 1M 2D PPO)
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_ppo.py `
  --bc-model ajanlar\ajan_v5\models\bc_init.zip `
  --iosm-dir ajanlar\ajan_v5\models\iosm `
  --run-dir ajanlar\ajan_v5\v5.3 `
  --n-envs 14 --warmup-steps 50000 --total-steps 1000000 --eval-workers 12

# Başka bilgisayarda 250k checkpoint'ten birebir devam (kalan 750k, KL 0.03 -> 0)
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_ppo.py `
  --bc-model ajanlar\ajan_v5\v5.3\checkpoints\ajan_v5_250k.zip `
  --kl-ref-model ajanlar\ajan_v5\models\bc_init.zip `
  --iosm-dir ajanlar\ajan_v5\models\iosm `
  --run-dir ajanlar\ajan_v5\v5.3 `
  --n-envs 14 --warmup-steps 0 --total-steps 750000 `
  --kl-beta 0.03 --kl-decay-steps 250000 `
  --eval-workers 12 --overwrite
```

- Canlı grafik & röntgen raporu: `ajanlar\ajan_v5\<versiyon>\rapor.html`
- Çekirdek sayısı düşükse `--n-envs` ve `--eval-workers` değerlerini işlemcine göre düşür (ör. `8` veya `6`).

### B) Standart Sınav (`60` C++ + `30` IOSM-Orta) & Elo Ligi

```powershell
# Standart sınav + BVR-Viewer kayıtları
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\eval.py `
  --model ajanlar\ajan_v5\v5.3\checkpoints\ajan_v5_250k.zip `
  --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12 --record

# Checkpoint'ler + 6 C++ Elo ligi
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\elo.py `
  --mode league --models ajanlar\ajan_v5\models\bc_init.zip ajanlar\ajan_v5\v5.3\checkpoints\*.zip --workers 12
```

### C) Tek Maç Hızlı İzleme (~5 sn, BVR-Viewer `"Ajan"` Paneliyle)

```powershell
# Model vs C++
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\watch.py `
  --blue ajanlar\ajan_v5\v5.3\checkpoints\ajan_v5_250k.zip --red cpp:banzai --name izle_test

# Model vs Model (Self-Play)
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\watch.py `
  --blue ajanlar\ajan_v5\v5.2\checkpoints\ajan_v5_250k.zip `
  --red ajanlar\ajan_v5\v5.2\checkpoints\ajan_v5_1003k.zip --name sp_250k_vs_1003k
```

### D) Uçuş Kayıtlarını Görüntüleme (`BVR-Viewer`)

```powershell
.venv\Scripts\python.exe BVR-Viewer\viewer.py --recording recordings
```

Tarayıcıda **`http://127.0.0.1:8765`** adresini aç.

---

## 3. Önemli Belgeler & Klasörler

| Yol | Açıklama |
|---|---|
| [ajanlar/ajan_v5/KOMUTLAR.md](ajanlar/ajan_v5/KOMUTLAR.md) | `ajan_v5` baştan sona uygulama sırasıyla komut rehberi |
| [ajanlar/YAPILACAKLAR.md](ajanlar/YAPILACAKLAR.md) | Yol haritası (`bvr-rl` temizlik, Kızılelma, sensörlü faz, 3D) |
| [ajanlar/ajan_v5/v5.0/ingredients.md](ajanlar/ajan_v5/v5.0/ingredients.md) | Kilitli `v5` mimari, `129` girdi tablosu ve ödül tasarımı |
| [ajanlar/ajan_v5/v5.2/ingredients.md](ajanlar/ajan_v5/v5.2/ingredients.md) | `v5.2` koşu sonuçları ve uçuş analizi |
| [ajanlar/ajan_v5/v5.3/ingredients.md](ajanlar/ajan_v5/v5.3/ingredients.md) | `v5.3` (`50–90 NM`, `900 s`, winchester, pitbull/zikzak) reçetesi |
| [projects/otopilot_cpp_multi_pilot/PILOT_TIPLERI.md](projects/otopilot_cpp_multi_pilot/PILOT_TIPLERI.md) | 6 farklı C++ pilot arketipinin taktik ve parametre özeti |
| [packages/bvr-sim/simulator/README.md](packages/bvr-sim/simulator/README.md) | Simülatör CLI ve Python API |
| [BVR-Viewer/README.md](BVR-Viewer/README.md) | Görüntüleyici kullanımı |

---

## 4. Sık Karşılaşılan Sorunlar

- **`otopilot_bridge.dll` bulunamadı / yüklenemedi:** Adım 4'teki `otopilot_cpp_multi_pilot` CMake derlemesini çalıştır; MinGW `bin\` klasörünün `PATH`'te olduğundan emin ol.
- **`ModuleNotFoundError` (`simulator`, `bvr_pilots`, `otopilot_agent`):** Adım 3'teki `pip install --no-deps -e` kurulumunu `.venv\Scripts\python.exe` ile tekrar çalıştır.
- **Paralel çekirdek sayısı (`--n-envs`, `--eval-workers`):** Yeni bilgisayardaki CPU çekirdek sayısına göre düşür veya artır.
