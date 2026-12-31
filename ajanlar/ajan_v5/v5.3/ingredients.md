# `ajan_v5.3` — İçindekiler

- **Durum:** hazır (koşu öncesi)
- **Temel Mimari & Gözlem:** [v5.0/ingredients.md](../v5.0/ingredients.md) ile aynı (`tam-1` 129 → Attention Pooling 109, 9×3×2 eylem uzayı, 2D sabit `10,000 m`).
- **Başlangıç Ağırlığı:** `ajanlar/ajan_v5/models/bc_init.zip` (veya sıcak başlangıç için `ajanlar/ajan_v5/v5.2/checkpoints/ajan_v5_250k.zip`, `--kl-ref-model bc_init.zip`)

---

## `v5.2` → `v5.3` Değişiklikleri

| Alan | `v5.2` | `v5.3` |
|---|---|---|
| **Başlangıç Menzili** | `30–65 NM` (sınav `30–60 NM`) | **`50–90 NM`** (sınav `50–90 NM`) |
| **Bölüm Süresi** | `600 s` | **`900 s`** + **`winchester` erken bitiş** (iki tarafın raf+havada füzesi 0 ise hemen biter) |
| **Bölüm Sonu Ödülü** | `vurma +1.0 / vurulma -1.60 / takas -0.85 / vuramama -0.20` | **`vurma +1.0 / vurulma -1.10 / takas -0.70 / vuramama -0.40`** |
| **Pitbull Olay Ödülü** | Yok | **`+0.02` / füze** (ilk pitbull anında tek seferlik, maks `+0.08`) |
| **Zikzak Cezası** | Yok | **`-0.001` / adım** (yalnız `sol ↔ sağ` doğrudan ters yöne sıçramada) |
| **KL-Çapası** | `0.06 → 0.00` (`500k`) | Değiştirilmedi (`0.06 → 0.00`, `500k`) |
| **Self-Play Kayıtları** | Yok | Her checkpoint sınavında **`selfplay_*`** 2 BVR-Viewer kaydı (`50nm_headon`, `75nm_cross_r`) |

---

## Sonraki Aşama (3D Geçiş Planı — Notlar)
- **Art yakıcı yok:** 3D'de de itki `[0.10, 0.30, 0.50]` (askeri güç) kalacak.
- **Ana Ajan:** `v5.3`'ün en iyi 2D checkpoint'inden gövde + 3 kafa aktarılıp yanına **4. kafa (dikey: dal / düz / tırman)** eklenerek sıcak başlatılacak.
- **3D IOSM Toplama:** Mevcut 2D (`10 km`) IOSM'ler 3D'de OOD kalacağı için, 3D'ye geçerken `otopilot_cpp_multi_pilot --3d` (AB kapalı, `15k–38k ft` rastgele irtifalar, `50–90 NM`) üzerinden **6'lı 3D IOSM (`ep3 / ep10 / ep25`)** toplanacak.
- **3D Değerlendirme:** 3D C++ (`60` maç, 3 irtifa bandı) + 3D IOSM-Orta (`30` maç) + 3D Checkpoint Elo Ligi (`elo_v5.py --mode league`).

