# `ajan_v6.0` — Sıralı Uygulama Komutları

> Tüm komutlar depo kökünden (`workspace-sade\`) çalıştırılır.
> Tüm sensör, mimari (`GRU(128)` + Asimetrik Kritik), ödül ve rakip ayarları tek dosyadan okunur: [v6.0/config.yaml](v6.0/config.yaml)

---

### Tek Komutla Tüm Hattı Çalıştır (Önerilen)

Adım 1a → 1b → 2a → 2b → 3a → 3b → 4'ün tamamını sırayla çalıştırır. Yarım kalırsa aynı komutu tekrar çalıştırdığında tamamlanmış `.npz` / `.zip` / sınav çıktılarını otomatik atlar; hata alırsa o adımda durur.

```powershell
# Tüm adımlar (BC veri -> BC eğitim -> Elo/Karne -> Kritik Isıtma + PPO)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\run_pipeline.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml

# (Opsiyonel) Önce sadece ne çalıştıracağını kontrol et (hiçbir şey koşmaz)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\run_pipeline.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml --dry-run

# (Opsiyonel) BC + Elo + Karne bitince dur, sonuçları görüp sonra aynı komutla PPO'ya devam et
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\run_pipeline.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml --stop-after bc-eval
```

*(Farklı bilgisayarda çekirdek sayısı için `--workers 8 --n-envs 8`, mevcut çıktıları ezmek için `--force` ekleyebilirsin. Özet günlük `ajanlar\ajan_v6\pipeline_v6.0.log` dosyasına yazılır.)*

---

### Tek Tek Çalıştırmak İstersen: Adım 1 — Sensörlü BC Verisi Toplama (`50–60 NM`, 5. Nesil Sensör + `episode_starts`)

```powershell
# 1a) 6'lı sensörlü IOSM veri seti (6 pilot × 300 uçuş, DART=0.0)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\collect_bc.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml --all-iosm --episodes 300 --dart 0.0 --workers 12

# 1b) Ana ajan BC veri seti (standart_skate × 1500 uçuş, DART=0.08)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\collect_bc.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml --teacher standart_skate --episodes 1500 --dart 0.08 `
  --workers 12 --out ajanlar\ajan_v6\bc_data\main_standart_skate.npz
```

---

### Adım 2 — Sekanslı GRU BC Eğitimi (`bc_init.zip` + 18 Sensörlü IOSM)

```powershell
# 2a) 6'lı sensörlü GRU IOSM modelleri (ep3, ep10, ep25 = 18 model)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml `
  --all-iosm-dir ajanlar\ajan_v6\bc_data --epochs 25 --save-epochs 3,10,25

# 2b) Ana ajan GRU BC ön-eğitimi (bc_init.zip)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml `
  --data ajanlar\ajan_v6\bc_data\main_standart_skate.npz --epochs 30
```

---

### Adım 3 — Sensörlü BC & IOSM Kalite Kontrolü (Elo + Standart Sınav)

```powershell
# 3a) 18 Sensörlü IOSM merdiven + Elo kontrolü
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\elo.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml --mode iosm-check `
  --bc-model ajanlar\ajan_v6\models\bc_init.zip --workers 12

# 3b) bc_init.zip başlangıç karnesi (60 C++ stres testi + 30 adil sensörlü IOSM + BVR-Viewer kayıtları)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\eval.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml `
  --model ajanlar\ajan_v6\models\bc_init.zip --workers 12 --record
```

---

### Adım 4 — Aşama 2 (Kritik Ön-Isıtma) + Aşama 3 (Sekanslı GRU PPO)

```powershell
# Tek satır! Tüm ayarlar ajanlar\ajan_v6\v6.0\config.yaml dosyasından okunur:
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_ppo.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml
```

*(Çekirdek sayısı düşük başka bir bilgisayarda sadece `--n-envs 8 --eval-workers 8` ekleyerek ezebilirsin; yarım kalan koşudan devam için `--overwrite` ekle.)*

---

### Adım 5 — Tek Maç İzleme & Checkpoint Elo Ligi

```powershell
# Tek maç BVR-Viewer kaydı (GRU & sensör otomatik algılanır)
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\watch.py `
  --blue ajanlar\ajan_v6\models\bc_init.zip --red cpp:banzai --name izle_v6_bc_vs_banzai

# Sensörlü Checkpoint Elo Ligi
.\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\eval\elo.py `
  --config ajanlar\ajan_v6\v6.0\config.yaml --mode league `
  --models ajanlar\ajan_v6\models\bc_init.zip ajanlar\ajan_v6\v6.0\checkpoints\*.zip --workers 12
```
