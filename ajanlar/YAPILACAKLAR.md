# Yapılacaklar Listesi (`workspace-sade`)

1. **[ ] `v5.3` Eğitimi Sonrası `bvr-rl` Temizlik & Dosya Sadeleştirme:**
   - Eski `v4` kalıntılarını sil veya `legacy_v4/` altına kaldır (`run.py`, `eval.py`, `settings.py`, `model_info.py`, `env/combat_env.py`, `env/conditions.py`, `training/train.py`, `training/monitor.py`, `training/report_html.py`, `stages/`, `bridge/`, `recording/`, `analyse/`).
   - `training/policy.py` yolunu `.zip` uyumluluğu için **kesinlikle koru**; diğer aktif dosyaları `v5` ekinden arındır (`env/`, `training/`, `eval/`).
   - 6 dosyadaki tekrarlı `MULTI_PILOT_PY` `sys.path` eklemesini tek yardımcıya (`scenarios.py` → `make_cpp_controller`) al.
   - **`train_v5.py` (485L)** → `kl_ppo.py` (~100L) + `callbacks.py` (~150L, ölü `sp_interval` sil) + `train_ppo.py` (~110L).
   - **`eval_v5.py` (494L) + `elo_v5.py` (434L):** `_run_eval_match` (171L) sadeleştir, ortak kontrolcü/sonuç yardımcısı paylaş.
   - **`xray_v5.py` (367L):** `compute_model_xray` (193L) fonksiyonunu 4 küçük alt fonksiyona böl.
   - **`report_v5.py` (1851L):** `report_charts.py` (SVG/tablo) + `report_sections.py` (Tab 2/3/yorum) + `report.py` (veri yükleme + HTML) olarak böl.
2. **[ ] 2D Kızılelma (`KZL vs KZL`, sensörsüz) Geçişi:**
   - `Workspace-moduler`'den `kizilelma.yaml` + `jsbsim_data/aircraft/kizilelma/` + `profiles.py` aktarımı.
   - `otopilot_cpp_multi_pilot` içine `KIZILELMA` profili (`max_g=7.0`, `out_g=4.0`, `throttle_mil=1.00`) + derleme + 5 sn seyir Mach testi.
   - `agent_pilots.py` profil tabanlı itki + `scenarios.py` ve `v5/` script'lerine `--aircraft F16|KIZILELMA`.
   - `ajanlar/ajan_kzl/`: Aşama 0 → `bc_init_kzl.zip` + 6'lı KZL IOSM (`18` model) → `v1.0` 2D PPO.
3. **[ ] 2D Kızılelma Sensörlü (`sensors: true` — POMDP + Hafıza):**
   - `+18.1 NM` stealth (`rcs_m2=0.5`), `track_age_s`, RWR girdileri ve hafıza (GRU / frame-stack) tasarımı.
4. **[ ] 3D Geçişi (Art yakıcısız, `throttle_mil` tavanlı):**
   - 4. dikey kafa (dal / düz / tırman) + `15k–38k ft` 3D IOSM toplama + aşağı bakış `in_notch` + 3D Elo ligi.
