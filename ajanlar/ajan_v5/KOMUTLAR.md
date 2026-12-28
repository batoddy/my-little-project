# `ajan_v5.0` Adım Adım Komut Rehberi

> Tüm komutlar `workspace-sade` kök klasöründen, aşağıdaki **uygulama sırasına göre** çalıştırılır.

---

## Adım 0 — Ön Kontrol (C++ Derleme & Python Birim Testleri)

### 0a. Çoklu C++ Pilot (`otopilot_cpp_multi_pilot`) Derleme & Test

```powershell
$dir = "projects\otopilot_cpp_multi_pilot"
$T = "C:/Users/PC_100~3/tools/mingw64"
$env:PATH = "$T/bin;" + $env:PATH
cmake --build "$dir\build" -j
& "$dir\build\maneuver_test.exe"
& "$dir\main.exe" --list-presets
```

### 0b. `ajan_v5.0` Çekirdek Birim Testleri

```powershell
.\.venv\Scripts\python.exe -m pytest projects\bvr-rl\tests\test_v5_core.py -v
```

---

## Adım 1 — Aşama 0: Nicemleme Doğrulama Kapısı (60 Maç) ✅

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\quantize_cpp.py --workers 12 --record
```

*(Örnek kayıtlar: `recordings\asama0_nicemleme_standart_skate\`)*

---

## Adım 2 — Aşama 1: BC Veri Toplama & Eğitim (Ana Ajan + 6'lı `BC-IOSM`)

### 2a. Ana Ajan (`standart_skate`, DART `%8`, `1500` uçuş → `bc_init.zip`)

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\collect_bc.py --teacher standart_skate --episodes 1500 --dart 0.08 --workers 6 --out ajanlar\ajan_v5\bc_data\main_standart_skate.npz
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\train_bc.py --data ajanlar\ajan_v5\bc_data\main_standart_skate.npz --out ajanlar\ajan_v5\models\bc_init.zip --epochs 30
```

### 2b. 6'lı `BC-IOSM` Rakip Takımı (`18` kopya: `ep3` / `ep10` / `ep25`)

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\collect_bc.py --all-iosm --episodes 300 --dart 0.0 --workers 6 --out-dir ajanlar\ajan_v5\bc_data
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\train_bc.py --all-iosm-dir ajanlar\ajan_v5\bc_data --out-dir ajanlar\ajan_v5\models\iosm --epochs 25 --save-epochs 3,10,25
```

*(Tek pilot için `--all-iosm` yerine `--teacher banzai --out ajanlar\ajan_v5\bc_data\iosm_banzai.npz` kullanılır.)*

---

## Adım 3 — PPO Öncesi Kalite Kontrolü (`BC` Karnesi + `IOSM` Merdiven Elo)

### 3a. 18 IOSM Modelinin Merdiven Kontrolü (~2 dk — `ep3 < ep10 < ep25` olmuş mu?)

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\elo_v5.py --mode iosm-check --bc-model ajanlar\ajan_v5\models\bc_init.zip --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12
```

*(Özet: `ajanlar\ajan_v5\eval\iosm_check\elo_ozet.txt`)*

### 3b. `bc_init.zip` Standart Sınav & BVR-Viewer Karar Analizi (`60` C++ + `30` IOSM-Orta)

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\eval_v5.py --model ajanlar\ajan_v5\models\bc_init.zip --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12 --record
```

*(Karne ve BVR-Viewer `"Ajan"` panelli örnek kayıtlar: `recordings\sinav_bc_init\`)*

---

## Adım 4 — Aşama 2 (Kritik Ön-Isıtma) & Aşama 3 (2D PPO + KL-Çapası + PFSP/IOSM/6 C++)

### Tek Komutta (Önerilen: önce `50k` Isıtma → `after_warmup.zip`, hemen ardından `3M` PPO)

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\train_v5.py --bc-model ajanlar\ajan_v5\models\bc_init.zip --iosm-dir ajanlar\ajan_v5\models\iosm --run-dir ajanlar\ajan_v5\runs\v5_0 --n-envs 14 --warmup-steps 50000 --total-steps 3000000 --eval-workers 12
```

### Ayrı Ayrı Koşturmak İstersen

```powershell
# Sadece Asama 2 (50k kritik isitma -> after_warmup.zip)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\train_v5.py --bc-model ajanlar\ajan_v5\models\bc_init.zip --iosm-dir ajanlar\ajan_v5\models\iosm --run-dir ajanlar\ajan_v5\runs\v5_0 --warmup-steps 50000 --total-steps 0

# Sadece Asama 3 (after_warmup.zip'ten basla, KL referansi bc_init.zip)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\train_v5.py --bc-model ajanlar\ajan_v5\runs\v5_0\after_warmup.zip --kl-ref-model ajanlar\ajan_v5\models\bc_init.zip --iosm-dir ajanlar\ajan_v5\models\iosm --run-dir ajanlar\ajan_v5\runs\v5_0 --warmup-steps 0 --total-steps 3000000 --eval-workers 12
```

*(Canlı grafik raporu: `ajanlar\ajan_v5\runs\v5_0\rapor.html`)*

---

## Adım 5 — Final Değerlendirme & Elo Lig Tablosu

### 5a. Final Model Standart Sınav & BVR-Viewer Kayıtları

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\eval_v5.py --model ajanlar\ajan_v5\runs\v5_0\ajan_v5_final.zip --iosm-dir ajanlar\ajan_v5\models\iosm --workers 12 --record
```

### 5b. Checkpoint'ler + 6 C++ Elo Lig Tablosu

```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\elo_v5.py --mode league --models ajanlar\ajan_v5\models\bc_init.zip ajanlar\ajan_v5\runs\v5_0\checkpoints\*.zip ajanlar\ajan_v5\runs\v5_0\ajan_v5_final.zip --workers 12
```

*(Özet: `ajanlar\ajan_v5\eval\elo_league\elo_ozet.txt`)*

---

## Ek — Yardımcı İzleme & C++ Test Komutları

### Tek Maç Model İzleme (~5 sn, BVR-Viewer `"Ajan"` karar paneliyle → `recordings/`)
```powershell
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\watch_v5.py --blue ajanlar\ajan_v5\models\iosm\iosm_standart_skate_ep25.zip --red cpp:banzai --name izle_standart25_vs_banzai
```
*(Model vs Model için `--red` yerine başka bir `.zip` yolu da verebilirsin; `--geom 0..9` ile geometri seçilir.)*

### Tek Kayıtlı C++ Maçı (BVR-Viewer → `recordings/<name>`)

```powershell
.\.venv\Scripts\python.exe projects\otopilot_cpp_multi_pilot\python\run_match.py --blue standart_skate --red banzai --altitude 10000 --range 50 --name deneme_10km
```

### 6'lı C++ Round-Robin Turnuva (`recordings/<name>` + `ozet.txt` + `sonuclar.csv`)

```powershell
.\.venv\Scripts\python.exe projects\otopilot_cpp_multi_pilot\python\run_tournament.py --altitude 10000 --matches-per-pair 1 --workers 12 --name turnuva_10km
```
