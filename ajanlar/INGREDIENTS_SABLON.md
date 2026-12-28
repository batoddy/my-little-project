# Ajan Tarifi Şablonu (`INGREDIENTS_SABLON.md`)

> **Bu dosya nedir?**
> Her eğitilecek ajanın bütün "malzemelerinin" tek yerdeki standart kaydı: kimlik, model, ortam, ödül, eylem kafaları,
> birimli/ölçekli girdi tablosu, eğitim planı, değerlendirme ve sapmalar.
>
> **Zorunlu Kurallar (İnsan + AI Ajanlar İçin):**
> 1. **Eğitimden önce** bu şablon kopyalanıp `ajanlar/<ajan_adi>/ingredients.md` olarak doldurulur.
> 2. **Değerler ayar dosyalarından alınır**, hafızadan tahmin yazılmaz. Her bölümde kaynak dosya belirtilir.
> 3. **Bilinmeyen veya henüz karar verilmemiş alanlar `—` olarak bırakılır.**
> 4. **Eğitim başladıktan sonra** değişen her şey üstteki tablolara dokunulmadan **8. Sapmalar ve Sonuçlar** bölümüne tarih + neden ile yazılır.

---

# Ajan Tarifi: `<ajan_adi>`

## 0. Kimlik ve Soy Ağacı

| Alan | Değer |
|---|---|
| Ajan adı | `<ajan_adi>` |
| Durum | `planlandı` / `eğitimde` / `tamamlandı` / `arşiv` |
| Tarih | `YYYY-AA-GG` |
| Depo / Dal / Commit | `<depo>` · `<dal>` · `<commit>` |
| Üzerine kurulduğu model | `— (sıfırdan)` *(veya `ajanlar/<onceki>/model.zip` üzerine 3D / ince ayar)* |
| Uçak profili | `<F-16 / Kızılelma, art yakıcı durumu>` |
| Bilgi modeli | `Tam bilgi (sensors: false)` veya `Sensörlü (radar + RWR + MAWS)` |
| Boyut & Görev sahası | `2D / 3D` · saha yarıçapı `— NM`, mühlet `— s` |
| Gözlem sürümü | `<benzersiz_ad>`, `<N>` girdi *(aynalama: `Yok / Var`)* |
| Hipotez *(tek cümle)* | `—` *(Bu ajanla hangi tek soruyu test ediyoruz?)* |

---

## 1. Ajan (Algoritma ve Hiperparametreler)

> Kaynak: `common.yaml`, `training/train.py`, `training/policy.py`

### A. Algoritma ve Ağ Mimarisi

| Bileşen | Değer | Açıklama |
|---|---|---|
| Algoritma | `—` | Örn. PPO + `MaskedActorCriticPolicy` (`−1e8` maske) |
| Hafıza | `—` | Yok (MLP) / LSTM / GRU / Frame-Stacking + elle verilen geçmiş |
| Özellik Çıkarıcı | `—` | Düz vektör veya Attention / Entity Encoder yapısı |
| Aktör Ağı (Politika) | `—` | Katman boyutları, aktivasyon, çıkış kafaları |
| Kritik Ağı (Değer) | `—` | Katman boyutları, aktivasyon, ayrı/paylaşımlı |

### B. PPO ve Eğitim Hiperparametreleri

| Parametre | Değer | Açıklama |
|---|---|---|
| `decision_ticks` (karar adımı) | `— s` (`— tick × 1/12 s`) | Yeni komut aralığı |
| `gamma` / `gae_lambda` | `—` / `—` | İndirim faktörü ve GAE katsayısı |
| `clip_range` / `vf_coef` / `max_grad_norm` | `—` / `—` / `—` | PPO kırpma, değer ağırlığı, gradyan sınırı |
| `learning_rate` (`lr`) | `—` | Öğrenme hızı ve çizelge |
| `ent_coef` | `—` | Keşif (entropi) katsayısı |
| Kafa entropi çarpanları | `itki × —` · `ateş × —` | Kafa bazlı entropi ölçekleri |
| `n_envs` × `n_steps` | `— × —` | Güncelleme başına toplam karar |
| `batch_size` / `n_epochs` / `seed` | `—` / `—` / `—` | Optimizasyon ayarları ve tohum |
| Başlangıç eğilimleri / BC koruması | `—` | Varsa kritik ön-ısıtma, KL-çapası veya başlangıç olasılıkları |

---

## 2. Ortam

> Kaynak: `common.yaml`, senaryo / `episode.yaml`

- **Simülatör:** `bvr-sim` (JSBSim, fizik adımı `1/120 s`, tick `1/12 s`)
- **Uçaklar:** Mavi `—` · Kırmızı `—`
- **Füze:** `—` · Mavi `—` adet · Kırmızı aşamaya göre
- **Sensörler:** `—`
- **Saha Sınırı:** `—`
- **Atış Kuralları:** Atış onayı `— adım` · Salvo bekleme (`fire_cooldown_s`) `— s`

---

## 3. Ödül Fonksiyonu

> Kaynak: `common.yaml → reward`, hesaplama `env/reward.py`

### A. Bölüm Sonu (Terminal)
| Sonuç | Değer | Açıklama |
|---|---|---|
| Düşmanı düşürme (`enemy_down`) | `—` | Mavi sağ, kırmızı vuruldu |
| Rafta kalan füze (`missile_value`) | `—` | Yalnız `enemy_down` durumunda mı? |
| Kimse düşmedi / Rakip saha dışı (`no_kill`) | `—` | Süre doldu veya rakip sahadan çıktı |
| Takas (`trade`) | `—` | İki taraf da düştü |
| Vurulma / Mavi saha dışı / Çakılma (`hit`) | `—` | En kötü sonuç |

- **Sonuç Merdiveni Kontrolü** *(kural: `düşür > kimse düşmedi > takas > vurulma`)*: `—`

### B. Sürekli (Adım-Başı)
| Kalem | Değer | Koşul / Açıklama |
|---|---|---|
| Geçen zaman (`idle_step`) | `—` | Her karar adımında |
| Zarf güvenlik tabanı | `—` | Yalnız tehlikeli irtifa / stall altında |

### C. Potansiyel — PBRS (`F = γ · Φ(s') − Φ(s)`; `γ` = PPO'nun `γ`'sı; `Φ = 0` yalnız gerçek bitişte, süre dolumunda değil)
| Potansiyel Bileşeni | Formül / Ağırlık | Açıklama |
|---|---|---|
| `—` | `—` | `—` |

### D. Olay Ödülleri (Varsa)
- `Yok` *(varsa tablo olarak yazılır)*

---

## 4. Çıktı Kafaları (Eylem Uzayı)

> Kaynak: `env/actions.py`. Kafa sırası modelin parçasıdır; değişirse eski modeller açılmaz.

**Toplam Yapı:** `[— × — × —]`

| Kafa | Seçenek Sayısı | Seçenekler ve Limitler |
|---|---|---|
| 1. Manevra | `—` | `—` |
| 2. İtki | `—` | `—` |
| 3. Ateş | `2` | `atma (0)` · `at (1)` *(maske şartları)* |
| 4. İrtifa *(3D)* | `—` | `—` |

---

## 5. Girdiler (Gözlem Uzayı)

> Kaynak: `env/observation.py`. Her grup ayrı tabloda, birim ve normalizasyon katsayısıyla yazılır.

- **Sürüm & Toplam Boyut:** `<sürüm>`, `<N> sayı`

### 5.1. Kendi Uçağım ve Ortam (`— sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` |

### 5.2. Düşman Uçak (`— sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` |

### 5.3. Düşman Füzeleri (`— yuva × —`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` |

### 5.4. Füze Sayıları (`— sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` |

### 5.5. Kendi Füzelerim (`— yuva × —`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` |

### 5.6. Geçmiş (`— sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` |

---

## 6. Eğitim Planı (Taklit / Müfredat / Self-Play)

> Kaynak: `curriculum.yaml` / `stages/*/train.yaml`. Rakiplerin sürümleri, karışım oranları ve üzerine çıkılan aşamalar sırayla yazılır.

- **Tür:** `—` *(Taklit + Self-Play / Müfredat / Üzerine 3D genişleme)*
- **Toplam Bütçe:** `—`

| # | Aşama | Tür | Rakip(ler), Sürüm & Oran | Başlangıç / Süre | Bütçe (Oyun / Karar) | Geçiş / Bitiş Şartı |
|---|---|---|---|---|---|---|
| 1 | `—` | `—` | `—` | `—` | `—` | `—` |

---

## 7. Değerlendirme Ölçütleri

- **Ana Ölçüt:** `—`
- **Hazır Test Katmanları:** `—`
- **Kıyas Çizgisi (Baseline):** `—`
- **Başarı Kapısı:** `—`

---

## 8. Sapmalar ve Sonuçlar *(Eğitim sırasında ve sonrasında doldurulur)*

- **Sapmalar:** `—` *(Tarih · ne değişti · neden)*
- **Sonuç Özeti:** `—` *(Toplam süre/adım, en iyi model, öne çıkan davranışlar, tespit edilen açıklar, sonraki ajan için not)*
