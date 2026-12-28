# Ajan Tarifi (`ingredients.md`) — `ajan_v5` *(Gemini Taslak / Standart Örnek)*

> **Kural:** Her eğitim başlamadan önce bu dosya `ajanlar/<ajan_adi>/ingredients.md` olarak doldurulur.
> Eğitim sırasında bir ayar değişirse bu dosya da güncellenir; eğitim bitince en alttaki **Sonuç Özeti** doldurulur.

---

## 0. Kimlik ve Soy Ağacı
- **Ajan Adı:** `ajan_v5`
- **Tarih / Dal / Commit:** `2026-12-28` · `[Belirlenecek]` · `[Belirlenecek]`
- **Temel Model (Soy Ağacı):** `sıfırdan` *(sonradan üzerine 3D/Kızılelma çıkılırsa temel model yolu buraya yazılır)*
- **Uçak Profili:** `F-16 (art yakıcısız, throttle_mil=0.50)` *(ileride `Kızılelma`)*
- **Boyut & Saha:** `2D (sabit savaş irtifası)` · Görev sahası: `70 NM` yarıçap, `30 s` mühlet · Bölüm sınırı: `[300–360 s / Belirlenecek]`
- **Fizik / Sim:** `bvr-sim (JSBSim 12 Hz iç döngü)`

---

## 1. Ajan (Algoritma ve Hiperparametreler)
- **Algoritma:** `Maskable PPO` *(maskeli ateş kafası)*
- **Hafıza:** `Yok (saf MLP)` *(LSTM / GRU / Frame-Stacking eklenirse boyut ve pencere buraya yazılır)*
- **Ağ Mimarisi:** `[256, 256]` MLP *(Aktör ve Kritik ayrı / paylaşımlı bilgisi: `[Belirlenecek]`)*
- **Karar Adımı:** `1.5 s` (`18 tick`) *(veya `2.0 s` — `[Belirlenecek]`)*
- **İndirim Faktörü (`gamma`):** `0.9962` *(1.5 s için; 2.0 s ise `0.995`)*
- **GAE (`gae_lambda`):** `0.95`
- **Öğrenme Hızı (`lr`):** `3e-4` · Çizelge: `constant` *(veya linear decay)*
- **Entropi (`ent_coef`):** `0.005` · Kafa ölçekleri: `itki = 0.05`, `ateş = 0.04`
- **Rollout & Optimizasyon:** `n_envs = 14`, `n_steps = 512`, `batch_size = 256`, `n_epochs = 10`, `seed = 0`
- **BC / KL Koruma (varsa):** Kritik ön-ısıtma `[50k–100k adım]`, KL-çapası `β: [Belirlenecek]`

---

## 2. Ödül Fonksiyonu

### A. Bölüm Sonu (Terminal)
| Sonuç | Değer | Açıklama |
|---|---|---|
| Düşmanı düşürme (`enemy_down`) | `+1.00` | Mavi sağ, kırmızı vuruldu |
| Rafta kalan füze (`missile_value`) | `+0.04 / füze` | Yalnız `enemy_down` durumunda |
| Kimse düşmedi / Rakip saha dışı (`no_kill`) | `-0.45` | Süre doldu veya rakip sahayı terk etti |
| Takas (`trade`) | `-0.65` | İki taraf da düştü (`-0.65 < -0.45`) |
| Vurulma / Mavi saha dışı / Çakılma (`hit`) | `-1.00` | En kötü sonuç |

### B. Sürekli (Adım-Başı)
- **Geçen zaman (`idle_step`):** `-0.0015 / adım` *(pasif barışı ve süre doldurmayı kapatır)*
- **Zarf güvenlik tabanı:** Normal uçuşta `0`; yalnızca `< 3000 ft` *(3D)* veya `< 0.50 Mach` *(stall yaklaşımı)* altında küçük ceza `[Belirlenecek]`

### C. Potansiyel — PBRS (`F = γ · Φ(s') − Φ(s)`, `Φ(bitiş) = 0`)
- **Özgül Enerji (`Φ_enerji`):** `w_E = 0.08 · clip((h + v² / (2g)) / H_ref, 0, 1)`
  - `H_ref`: uçağın kendi profil tavan enerjisi *(2D'de hızı, 3D'de irtifa+hızı birlikte korur; dalışı cezalamaz, farm yapılamaz)*

### D. Olay Ödülleri (Varsa)
- `Yok` *(eklenirse — ör. tehditsiz DL kopma cezası — değeri ve koşulu buraya yazılır)*

---

## 3. Çıktı Kafaları (Eylem Uzayı)
**Toplam Yapı:** `[9 × 3 × 2]` *(3D'de irtifa kafası eklenince `[9 × 3 × 5 × 2]` olur)*

- **1. Kafa — Manevra (`9` seçenek, `rel_turns`):**
  - `düz (0°)`
  - `sol 5° (1.5g)`, `sağ 5° (1.5g)`
  - `sol 15° (2.0g)`, `sağ 15° (2.0g)`
  - `sol 45° (3.0g)`, `sağ 45° (3.0g)`
  - `sol 90° (profile.out_g)`, `sağ 90° (profile.out_g)` *(F-16: 6g, Kızılelma: 4g — `[Belirlenecek]`)*
- **2. Kafa — İtki (`3` seçenek, `throttle_mil` oranı):**
  - `düşük (0.40 × mil)`
  - `seyir (0.70 × mil)`
  - `tam (1.00 × mil)`
- **3. Kafa — Ateş (`2` seçenek, dinamik maskeli):**
  - `atma (0)` / `at (1)`
  - Kısıtlar: `fire_cooldown_s = 10.0 s`, `fire_confirm_steps = 1`, tetik kapalıyken logit `−∞`
- **4. Kafa — İrtifa (`3D aşamasında eklenecek`):** `Yok`

---

## 4. Girdiler (Gözlem Uzayı)
- **Gözlem Sürümü:** `bvr-gozlem-5` *(veya Claude ile belirlenen yeni sürüm: `[Belirlenecek]`)*
- **Toplam Boyut:** `77 sayı` (`14 + 13 + 18 + 4 + 16 + 9 + 3`, aynalama: `Yok`)

### 4.1. Kendi Uçağım ve Ortam (`14 sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `irtifa` | `ft` | `/ 45.000` | Deniz seviyesinden irtifa |
| 2 | `Mach` | `Mach` | `/ 2.0` | Anlık Mach sayısı |
| 3 | `g_yuku` | `g` | `/ profile.max_g` | Anlık normal yük faktörü |
| 4–5 | `yatis (sin, cos)` | `rad` | `sin(φ), cos(φ)` (`[-1, 1]`) | Yatış açısının sürekli sin/cos gösterimi |
| 6 | `donus_hizi` | `°/s` | `/ 20.0` | Baş değişim açısal hızı |
| 7 | `ileri_ivme` | `g` | `× 1.0` *(doğrudan `g`)* | İleri/geri eksenel ivmelenme |
| 8 | `kalan_sure` | `s` | `clip(t_kalan / 600.0, 0, 2.0)` | Bölüm sonuna kalan süre |
| 9 | `atis_bekleme` | `oran` | `0..1` (`kalan / fire_cooldown_s`) | İki atış arası bekleme oranı (`0`: hazır) |
| 10 | `tetik_acik` | `bayrak` | `0` veya `1` | Ateş maskesi açık mı (`CAN_FIRE_INDEX`) |
| 11 | `saha_payi` | `oran` | `clip((R − d) / R, -0.5, 1.0)` | `+1` merkezde, `0` sınırda, `< 0` saha dışı |
| 12–13 | `merkez_aci (sin, cos)` | `rad` | `sin(α), cos(α)` (`[-1, 1]`) | Saha merkezine göreli yön (ATA) |
| 14 | `saha_disi_sure` | `oran` | `clip(outside_s / grace_s, 0, 1.5)` | Saha dışında geçirilen süre / mühlet (`30 s`) |

### 4.2. Düşman Uçak (`13 sayı` — görünmüyorsa hepsi `0`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `gorunur_mu` | `bayrak` | `0` veya `1` | Düşman tespit/izleme var mı |
| 2 | `menzil` | `NM` | `/ 100.0` | Düşmana 3B mesafe |
| 3–4 | `ATA (sin, cos)` | `rad` | `sin(ATA), cos(ATA)` (`[-1, 1]`) | Kendi burnumdan düşmana bakış açısı |
| 5–6 | `TA (sin, cos)` | `rad` | `sin(TA), cos(TA)` (`[-1, 1]`) | Düşmanın burnunun bana açısı (`0°` hot, `180°` cold) |
| 7 | `hiz` | `kt` | `/ 1000.0` | Düşman gerçek hava hızı (TAS) |
| 8 | `kapanma` | `kt` | `/ 2500.0` | İki uçak arası kapanma hızı (`closure`) |
| 9 | `radar_payi` | `oran` | `(gimbal − |TA|) / gimbal` | Düşman radar konisinin ne kadar içindeyim |
| 10 | `menzil / Rmax_im` | `oran` | `min(R / Rmax, 5.0)` | Kendi WEZ azami menziline oran |
| 11 | `menzil / NEZ_im` | `oran` | `min(R / NEZ, 5.0)` | Kendi kaçışsız menzilime (NEZ) oran |
| 12 | `menzil / dusman_NEZ` | `oran` | `min(R / NEZ_d, 5.0)` | Düşmanın kaçışsız menziline oran |
| 13 | `menzil / MAR_im` | `oran` | `min(R / MAR, 5.0)` | Kendi asgari kaçış menzilime (MAR) oran |

### 4.3. Düşman Füzeleri (`2 yuva × 9 = 18 sayı` — TTI tehlike sırasıyla, boşsa `0`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `var_mi` | `bayrak` | `0` veya `1` | Bu yuvada aktif tehdit füzesi var mı |
| 2 | `menzil` | `NM` | `/ 100.0` | Füzenin bana 3B mesafesi |
| 3–4 | `ATA (sin, cos)` | `rad` | `sin(ATA), cos(ATA)` (`[-1, 1]`) | Kendi burnuma göre füzenin geliş yönü |
| 5 | `Mach` | `Mach` | `/ 4.0` | Füzenin anlık Mach hızı |
| 6 | `kapanma` | `kt` | `/ 2500.0` | Füzenin bana kapanma hızı |
| 7 | `kalan_sure (TTI)` | `s` | `min(TTI, 120.0) / 60.0` (`0..2.0`) | Çarpmaya tahmini kalan süre |
| 8 | `pitbull` | `bayrak` | `0` veya `1` | Füze aktif arayıcısını açtı mı |
| 9 | `yenildi` | `bayrak` | `0` veya `1` | Füze kinematik olarak yenildi mi (`is_missile_defeated`) |

### 4.4. Füze Sayıları (`4 sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `rafimda_hazir` | `adet` | `/ 6.0` | Atılmaya hazır kendi füzelerim |
| 2 | `dusmanin_attigi` | `adet` | `/ 6.0` | Düşmanın toplam ateşlediği füze sayısı |
| 3 | `havada_dusman_fuzesi` | `adet` | `/ 6.0` | Şu an havadaki düşman füzesi sayısı |
| 4 | `havada_kendi_fuzem` | `adet` | `/ 6.0` | Şu an havadaki kendi füzem sayısı |

### 4.5. Kendi Füzelerim (`2 yuva × 8 = 16 sayı` — hedefe kalan süre sırasıyla, boşsa `0`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `var_mi` | `bayrak` | `0` veya `1` | Bu yuvada havada kendi füzem var mı |
| 2 | `Mach` | `Mach` | `/ 4.0` | Füzemin anlık Mach hızı |
| 3 | `gudumlu` | `bayrak` | `0` veya `1` | Datalink veya seeker güdümü aktif mi |
| 4 | `pitbull` | `bayrak` | `0` veya `1` | Füzem aktif arayıcıya geçti mi |
| 5 | `yenildi` | `bayrak` | `0` veya `1` | Füzem düşman tarafından kinematik olarak yenildi mi |
| 6 | `hedefe_menzil` | `NM` | `/ 100.0` | Füzemin hedefe 3B mesafesi |
| 7 | `hedefe_kalan_sure` | `s` | `min(TTI, 120.0) / 60.0` (`0..2.0`) | Füzemin hedefe tahmini varış süresi |
| 8 | `pitbulla_kalan` | `NM` | `clip((R − R_pitbull) / 30.0, 0, 1.5)` | Pitbull'a girmesine kalan menzil payı (`pitbull` ise `0`) |

### 4.6. Geçmiş / Son Eylem (`9 + 3 = 12 sayı`)
| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1–9 | `son_manevra` | `one-hot` | `0` veya `1` (`9` kanal) | Bir önceki adımda seçilen manevra |
| 10–12 | `son_itki` | `one-hot` | `0` veya `1` (`3` kanal) | Bir önceki adımda seçilen itki kademesi |

---

## 5. Eğitim Planı (Taklit / Müfredat / Self-Play)
> Her aşama sırasıyla yazılır; sonradan üzerine yeni eğitim çıkılırsa yeni satır olarak eklenir.

| Aşama | Tür | Rakip(ler) & Oran / Versiyon | Miktar | Geçiş / Bitiş Şartı |
|---|---|---|---|---|
| **1** | Taklit (`BC`) | `otopilot-cpp v1.0` *(çeşitli başlangıç + %5–10 gürültü)* | `[2.000–5.000 oyun]` (2D) | Val. kayıp yakınsaması + C++'a karşı `[%X]` |
| **2** | Kritik Isıtma | `otopilot-cpp v1.0` *(aktör dondurulmuş)* | `[50k–100k karar]` (2D) | Değer kaybı (`value_loss`) oturunca |
| **3** | RL + Self-Play | `%35 otopilot-cpp v1.0` · `%15 C++ varyantları (erken/sabırlı/agresif)` · `%50 PFSP geçmiş kopyalar` | `[5M karar]` (2D) | C++ ve varyantlarına karşı hedef başarı |
| **4** *(sonraki)* | 3D Genişleme | `%70 3D PFSP` · `%30 farklı irtifalı C++ v1.0` | `[Belirlenecek]` (3D) | `[Belirlenecek]` |

*(Eğer müfredat tabanlı bir ajansa, aynı tabloda Stage 1 / Stage 2 / Stage 3 şeklinde hedef rakip, adım sayısı ve sınav eşiği yazılır.)*

---

## 6. Değerlendirme Ölçütleri
- **Durum:** `[Henüz kesinleşmedi]`
- **Aday Batarya:**
  - `otopilot-cpp` (standart + varyantlar) karşısında `100` sabit tohumlu maç (düşürme %, hayatta kalma %, takas %, kimse düşmedi %, ortalama atış, DL kopma %)
  - Self-play geçmiş kontrol noktalarına karşı Elo / kazanma matrisi
  - BVR-Viewer ile birebir uçuş davranışı denetimi (düz uçuş, crank, savunma, recommit doğallığı)

---

## 7. Eğitim Sonucu Özeti *(Eğitim bitince doldurulur)*
- **Toplam Süre / Adım:** `-`
- **En İyi Model:** `-`
- **Öne Çıkan Davranışlar / Bulgular:** `-`
- **Tespit Edilen Açıklar / Sonraki Ajan İçin Not:** `-`
