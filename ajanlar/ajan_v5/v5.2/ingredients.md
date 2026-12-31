# `ajan_v5.2` — İçindekiler & Koşu Özeti

- **Durum:** tamamlandı (`1,003,520` karar, `2026-12-30 / 2026-12-31`)
- **Temel Mimari, Gözlem & Ödül:** [v5.0/ingredients.md](../v5.0/ingredients.md) ile aynı (`tam-1` 129 → Attention Pooling 109, 9×3×2 eylem uzayı, 1–2–3 + Özgül Enerji PBRS, 2D sabit `10,000 m`).
- **Başlangıç Ağırlığı:** `ajanlar/ajan_v5/models/bc_init.zip` (`standart_skate` 1.500 uçuş, DART `%8`)

---

## 1. `v5.2` Eğitim Hiperparametreleri (`v5.0` Farkları)

| Parametre | `v5.0` Taslak | `v5.2` Gerçekleşen |
|---|---|---|
| **Öğrenme Hızı (`lr`)** | `0.0003` | **`0.00015`** |
| **Entropi (`ent_coef`)** | `0.004` | **`0.002`** |
| **Kritik Ön-Isıtma (Aşama 2)** | `50,000` (aktör donuk) | `50,000` → `after_warmup.zip` |
| **Toplam PPO Adımı (Aşama 3)** | `3,000,000` | **`1,000,000`** (`1,003,520`) |
| **KL-Çapası (`kl_beta`)** | `0.02 → 0.0` (`300k`) | **`0.06 → 0.0`** (`500,000` adım) |
| **Rakip Havuzu (`V5CombatEnv`)** | `%45 PFSP / %30 IOSM / %25 C++` | **`%45 C++ / %35 IOSM / %20 PFSP`** |
| **Self-Play Kalite Kapısı** | — | `hay >= %65.0`, `ödül >= -0.60` (`sp_250k..1003k`) |
| **Paralel Ortam (`n_envs`)** | `14` | `14` (`~55–66 kr/s`) |

---

## 2. Sınav İlerlemesi (`60` C++ + `30` IOSM-Orta)

| Model / Adım | KL β | C++60 Düş% | C++60 Öl% | C++60 Ödül | IOSM30 Düş% | IOSM30 Öl% | Düz% | Mach | Sol↔Sağ `Rev` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bc_init.zip`** *(başlangıç)* | — | %16.7 | %0.0 | -0.19 | **%26.7** | %0.0 | %49.8 | 1.02 | `3–22` |
| **`ajan_v5_250k.zip`** *(en iyi)* | `0.031` | **%18.3** | **%0.0** | **-0.19** | %16.7 | **%0.0** | **%57.4** | **1.06** | `3–22` |
| **`ajan_v5_501k.zip`** | `0.001` | %5.0 | %0.0 | -0.35 | %10.0 | %0.0 | %52.0 | 1.03 | — |
| **`ajan_v5_752k.zip`** | `0.000` | %3.3 | %0.0 | -0.37 | %3.3 | %6.7 | %28.6 | 0.96 | — |
| **`ajan_v5_1003k.zip`** | `0.000` | %6.7 | %3.3 | -0.38 | %16.7 | %0.0 | %18.3 | 0.97 | **`47–141`** |
| **`ajan_v5_final.zip`** | `0.000` | %15.0 | %3.3 | -0.27 | %6.7 | %3.3 | %20.6 | 0.97 | — |

---

## 3. Uçuş Analizi Bulguları & Bir Sonraki Sürüm (`v5.3`) İçin Dersler

1. **`250k` En Temiz Checkpoint:** `KL > 0` iken BC disiplinini koruyup peş peşe yakın salvo (`27 → 23 → 20 NM`) ve gimbal sınırında (`56°–59.5°`) crank geliştirmiş; `%0` ölümle `banzai` (%90), `flank_notcher` (%10) ve `uzun_skate` (%10) düşürmüş.
2. **`500k` Sonrası `KL = 0` Çöküşü (Zikzak / Chattering):** `KL β = 0` olur olmaz `%85–91` berabere ortamındaki avantaj gürültüsü politikayı bozmuş (`KL_donus: 0.98 → 9.58`, `BC_fark: %13.7 → %67.7`). Ajan `düz` yerine `sol 2g ↔ sağ 4g` zikzak (`Rev: 47–141`, `Düz%: %18`) yapıp enerji kaybetmiş (`Mach 0.96`) ve 12 kayıtlı uçuşun 3'ünde (`standart`, `uzun`, `flank`) hiç ateş etmeden (`0 füze`, `ATA > 60° = %74–96`) kaçmış.
3. **Tetik Kilidi & `fire_confirm = 2`:** Teknik olarak sorunsuz (`fire_request == 2 × atış`).
4. **Sonraki Sürüm İçin Kilit Dersler:**
   - `kl_beta` sıfıra indirilmemeli (`kl_beta_min >= 0.015`).
   - `inside_nez_pct = %0.0` (tüm atışlar `0.58–0.64 Rmax` bandında); 2D beraberlik tavanını kırmak için ya yakın menzil / agresif senaryo ağırlığı artırılmalı ya da 3D'ye geçilmeli.
   - `eval_v5.py` içine self-play kayıt desteği eklenebilir.
