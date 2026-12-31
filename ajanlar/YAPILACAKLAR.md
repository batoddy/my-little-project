# Yapılacaklar Listesi (`workspace-sade`)

1. **[x] `bvr-rl` Temizlik & Dosya Sadeleştirme (Tamamlandı):**
   - Eski `v4` kalıntıları tamamen silindi (`run.py`, `eval.py`, `settings.py`, `model_info.py`, `common.yaml`, `target_exam.yaml`, `AJAN_REFERANS.md`, `KIRMIZI_PILOT.md`, `env/combat_env.py`, `env/conditions.py`, `training/train.py`, `training/monitor.py`, `training/report_html.py`, `stages/`, `bridge/`, `recording/`, `analyse/`).
   - `v5/` klasörü kaldırıldı; tüm aktif kod tek çatı altında (`env/`, `training/`, `eval/`, `report/`) birleştirildi (`training/policy.py` yolu `.zip` uyumluluğu için korundu). `INSIGHT_COLUMNS` / `decision_channels` / `agent_annotate` → `training/insight.py`, `simulator/main.py` `MODEL_FACTORY` → `eval.model_controller:v5_model_controller`.
   - 6 dosyadaki tekrarlı `MULTI_PILOT_PY` `sys.path`, `classify_outcome`, `count_shots` tek yardımcıya (`env/scenarios.py`) toplandı.
   - `train_v5.py` → `training/kl_ppo.py` + `training/callbacks.py` (50k mini-sınav girinti hatası düzeltildi, ölü `sp_interval` silindi) + `training/train_ppo.py`.
   - `eval/eval.py` (`_MatchTelemetry`), `eval/elo.py`, `eval/xray.py` (4 alt fonksiyon) ve `report/` (`charts.py` + `sections.py` + `report.py`) olarak modülerleştirildi; `DEVAM_KOMUTU_v5_3.txt`, `README.md`, `KOMUTLAR.md` güncellendi.
2. **[ ] Ajan `v6.0` — 2D F-16 Gerçekçi Sensör + Hafıza (`sensors: true`):**
   - `bvr-sim` sensör kuralları: AESA/MURAD tipi (`scan_period_s=0.0`, `62.2 NM`, `±60°`, `look_down_margin_m=300`, `notch_speed_kt=15`), `110 NM` tek yönlü RWR, 5. nesil füze uyarısı (`uv_boost` `30 NM` motor yanarken yön + orta safha sessiz + `<10 NM` pitbull RWR `M` yönü).
   - `Picture` sabit hızlı dead-reckoning (`≤ 30 s`) + `tam-2-sensor` (`100` float → `96`) + Asimetrik Kritik için `state_truth` (`134` float → `114`).
   - `GRU(128)` Aktör + Düz MLP Asimetrik Kritik + SB3 `PPO` alt sınıfı (`32`-adımlık sekans, `$L_{\text{aux}}$` ilk sürümde kapalı).
   - Başlangıç `50–60 NM`, rakip havuzu `%20 C++ / %50 Sensörlü IOSM / %30 Sensörlü Self-Play`, sıfırdan eksiksiz `ajanlar/ajan_v6/v6.0/ingredients.md` + 8 birim testi.
3. **[ ] 2D Kızılelma (`KZL vs KZL`, MURAD AESA):**
   - `Workspace-moduler`'den `kizilelma.yaml` + `jsbsim_data/aircraft/kizilelma/` + `profiles.py` aktarımı (`rcs_m2=0.5`, `g_max=7.0`, `throttle=0.40/0.70/1.00`).
   - `otopilot_cpp_multi_pilot` içine `KIZILELMA` profili + derleme + `v6` sensörlü kodla sadece uçak profili değiştirilerek eğitim.
4. **[ ] 3D Geçişi (Art yakıcısız, `throttle_mil` tavanlı):**
   - 4. dikey kafa (dal / düz / tırman) + `15k–38k ft` 3D IOSM toplama + gerçek aşağı-bakış `in_notch` (`look_down_margin_m=300`) + 3D Elo ligi.
