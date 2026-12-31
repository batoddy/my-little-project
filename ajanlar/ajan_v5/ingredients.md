
# Ajan Tarifi: `ajan_v5`

> **Kaynak:** Bu konuşmada kararlaştırdığımız tasarım + `workspace-sade` mevcut altyapısı (`ingredients_claude.md`).
> Henüz karar verilmeyen alanlar `—` olarak bırakılmıştır.

---

## 0. Kimlik ve Soy Ağacı

| Alan                      | Değer                                                                                                                                                                            |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ajan adı                 | `ajan_v5.2` *(aktif sürüm; `v5.0` → `v5.1` → `v5.2` evrimi Bölüm 9'da)*                                                                           |
| Durum                     | `hazır (eğitim öncesi — LayerNorm + SiLU + v5_env bootstrap düzeltmesi)`                                                                         |
| Tarih                     | `2026-12-30`                                                                                                                                      |
| Depo / Dal / Commit       | `workspace-sade` · `main` (`8451332`)                                                                                                             |
| Üzerine kurulduğu model | `Yok` *(sıfırdan; Aşama 1: `otopilot_cpp_multi_pilot` `standart_skate` taklidi)*                                                                                               |
| Uçak profili             | `F-16` (art yakıcısız, `throttle_mil = 0.50`, max `4g`)                                                                                                                        |
| Bilgi modeli              | **Tam bilgi** (`sensors: false`: düşman ve düşman füzeleri gerçek konumla, RWR boş)                                                                                |
| Boyut                     | **2D — sabit `10.000 m` (`32.808 ft`)**                                                                                                                                         |
| Gözlem sürümü         | `tam-1` (`129` ham sayı: `45` düz + `4×13` düşman füzesi + `4×8` kendi füzem → Attention Pooling ile `109` giriş) |
| Hipotez                   | `standart_skate` BC taklidi + 6'lı BC-IOSM rakip takımı + sade/enerji-PBRS ödüllü C++ çapalı PFSP self-play, kural tabanlı müfredattan daha temiz ve öldürücü 2D BVR üretir. |

---

## 1. Ajan (Algoritma ve Hiperparametreler)

### A. Algoritma ve Ağ Mimarisi

```text
  45 düz girdi (kendim + düşman + sayılar + geçmiş) ──────────────┐
  4 × 13 düşman füzesi (sıralamasız) ─► Attention Pooling (32) ───┼─► 109 vektör ─┬─► Aktör  [256, 256] ─► [9, 3, 2]
  4 × 8  kendi füzem   (sıralamasız) ─► Attention Pooling (32) ───┘               └─► Kritik [256, 256] ─► V(s)
```

| Bileşen | Değer | Açıklama |
|---|---|---|
| Algoritma | `PPO` (`stable-baselines3 2.9.2`) | Özel `MaskedActorCriticPolicy` (tetik kilitliyken "at" logit'i `−1e8`) |
| Hafıza | `Yok` (MLP) | Elle verilen geçmiş: `son_manevra`, `son_itki`, `atis_bekleme`, `atis_onay_sayaci` |
| Füze Kodlayıcı | `2 × Attention Pooling` (`32` + `32`) | Düşman (`4×13`) ve kendi (`4×8`) füzeleri ayrı kodlanır; boş yuvalar (`var_mi=0`) `−∞` maskeli |
| Aktör Ağı (Politika) | `[256, 256]` (`v5.0–5.1: Tanh`, **`v5.2+: LayerNorm + SiLU`**) | Kritik ağdan ayrı; çıkış `[9 manevra, 3 itki, 2 ateş]` |
| Kritik Ağı (Değer) | `[256, 256]` (`v5.0–5.1: Tanh`, **`v5.2+: LayerNorm + SiLU`**) | Aktör ağdan ayrı; çıkış tek skaler `V(s)` |

### B. PPO ve Eğitim Hiperparametreleri

| Parametre | Değer | Açıklama |
|---|---|---|
| `decision_ticks` (karar adımı) | `2.0 s` (`24 tick × 1/12 s`) | Ajanın yeni komut üretme aralığı |
| `gamma` | `0.995` | Gelecek ödül indirim faktörü |
| `gae_lambda` | `0.95` | Avantaj (GAE) önyargı–varyans dengesi |
| `clip_range` | `0.2` | PPO politika güncelleme kırpma sınırı |
| `vf_coef` / `max_grad_norm` | `0.5` / `0.5` | Değer kaybı ağırlığı ve gradyan kırpma sınırı |
| `learning_rate` (`lr`) | `0.00015` (`1.5e-4`) | Adam öğrenme hızı (`v5.0: 3e-4`, `v5.1: 1e-4`) |
| `ent_coef` | `0.002` | Keşif (entropi) katsayısı (`v5.0: 0.004`, `v5.1: 0.0015`) |
| Kafa entropi çarpanları | `itki × 0.15` · `ateş × 0.05` | Manevraya göre itki ve ateş kafalarının keşif ağırlığı |
| `n_envs` × `n_steps` | `14 × 512` (`7.168` karar) | Her PPO güncellemesinde toplanan toplam karar sayısı |
| `batch_size` / `n_epochs` | `256` / `10` | Mini-yığın boyutu ve veri üzerinden geçiş sayısı |
| `seed` | `0` | Tekrarlanabilirlik tohumu |
| Kritik ön-ısıtma (BC → PPO) | `50.000` karar | Aşama 2: aktör dondurulup yalnız `V(s)` eğitilir |
| KL-çapası (BC → PPO) | `β: 0.06 → 0.00` (`500.000` karar) | Aşama 3 başında BC savunmasını koruyup `500k`'da manevra keşfini tamamen serbest bırakan KL cezası |

---

## 2. Ortam

- **Simülatör:** `bvr-sim` (Python) + JSBSim F-16; fizik adımı `1/120 s`, tick `1/12 s`
- **Uçaklar:** Mavi `F-16` · Kırmızı `F-16`
- **İrtifa:** Sabit **`10.000 m`** (`32.808 ft`, 2D)
- **Füze:** `AIM-120C5` · Mavi `4` · Kırmızı `4`
- **Sensörler:** Kapalı (`source: truth`), RWR boş
- **Saha Sınırı:** Yok (kapalı)
- **Bölüm Süresi:** `600 s`
- **Atış Kuralları:** Salvo bekleme `10.0 s` · Atış onayı: art arda `2 adım` "at"

---

## 3. Ödül Fonksiyonu

> Kararlaştırılan sade **1–2–3 paketi**: Terminal sıralama + Zaman maliyeti + Özgül Enerji PBRS & Zarf Tabanı.

### A. Bölüm Sonu (Terminal)

| Sonuç                                 | Değer            | Açıklama                               |
| -------------------------------------- | ----------------- | ---------------------------------------- |
| Düşmanı düşürme (`enemy_down`) | `+1.00`         | Mavi sağ, kırmızı vuruldu            |
| Rafta kalan füze (`missile_value`)  | `+0.04 / füze` | Yalnız `enemy_down` durumunda         |
| Kimse düşmedi (`no_kill`)          | `-0.20`         | Süre doldu (mavi sağ, kırmızı sağ) |
| Takas (`trade`)                      | `-0.85`         | İki taraf da düştü                   |
| Vurulma / Çakılma (`hit`)          | `-1.60`         | En kötü sonuç                         |

### B. Sürekli (Adım-Başı)

| Kalem                                   | Değer              | Koşul / Açıklama                                                                |
| --------------------------------------- | ------------------- | ---------------------------------------------------------------------------------- |
| Geçen zaman (`idle_step`)            | `-0.0004 / adım` | Savunmayı bozmadan pasif barışı ve süre doldurmayı engeller              |
| Zarf güvenlik tabanı (`low_energy`) | `-0.004 / adım`  | Güvenli bölgede `0`; yalnız `< 0.50 Mach` (3D'de ek `< 3000 ft`) altında |

### C. Potansiyel — PBRS (`F = γ · Φ(s') − Φ(s)`)

| Potansiyel Bileşeni                     | Formül / Ağırlık                                   | Açıklama                                                                                      |
| ---------------------------------------- | ------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| **Özgül Enerji (`Φ_enerji`)** | `Φ_enerji = w_E · clip((h + v² / (2g)) / H_ref, 0, 1)` · `w_E = 0.08` · `H_ref = 17.000 m` | Sabit `10 km` 2D'de hızı/enerjiyi korur; dalışı veya tırmanışı bozmaz |

- **PBRS & 600s Bitiş Koşulları:**
  - `F`'deki `γ`, PPO'nun `γ`'sıyla **aynı** olmalı (`0.995`).
  - `reward.py` içinde `Φ = 0` yalnız **vurma / vurulma / takas** anında uygulanır; 600s süre dolumunda (`no_kill`) `Φ` sıfırlanmaz.
  - `v5_env.py` içinde 600s sonu gerçek sonlu-ufuk bitişi olduğu ve `no_kill = -0.20` terminal ödülü verildiği için `terminated = True, truncated = False` dönülür (aksi hâlde SB3 PPO `-0.20` üstüne `γ·V(s_600)` bootstrap ekleyerek `V(s_600) → -40` kaçağına girer).

### D. Olay Ödülleri

- `Yok` *(pitbull / datalink ödülü konmadı)*

---

## 4. Çıktı Kafaları (Eylem Uzayı)

**Toplam Yapı:** `[9 × 3 × 2]` *(3D'de 4. irtifa kafası eklenecek)*

| Kafa                 | Seçenek          | Detay                                                                                                                            |
| -------------------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **1. Manevra** | `9` (`turns`) | `sol 4g` · `sol 3g` · `sol 2g` · `sol 1.5g` · `düz` · `sağ 1.5g` · `sağ 2g` · `sağ 3g` · `sağ 4g` |
| **2. İtki**   | `3`             | `rölanti (0.10)` · `orta (0.30)` · `askeri (0.50)` *(art yakıcısız)*                                               |
| **3. Ateş**   | `2`             | `atma (0)` · `at (1)` (maskeli: WEZ, radar gimbal, hazır füze, salvo bekleme uygunsa açılır)                           |

---

## 5. Girdiler (Gözlem Uzayı)

> Sürüm: **`tam-1`** — Toplam **`129` ham sayı** (`15 + 14 + 52 + 4 + 32 + 12`).
> Düşman füzeleri (`4 × 13`) ve kendi füzelerim (`4 × 8`) **sıralamasız** olarak sabit 4 yuvada verilir ve ağ içinde
> ayrı **Attention Pooling** kodlayıcılarından (`32` + `32` boyut) geçer; boş yuvalar (`var_mi = 0`) maskelenir.

### 5.1. Ortam ve Kendi Uçağım (`15 sayı`)

| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `irtifa` | `ft` | `/ 40.000` | Deniz seviyesinden irtifa |
| 2 | `Mach` | `Mach` | `/ 2.0` | Anlık Mach sayısı |
| 3 | `g_yuku` | `g` | `/ profile.max_g` | Anlık normal yük faktörü |
| 4–5 | `yatis (sin, cos)` | `rad` | `sin(φ), cos(φ)` (`[-1, 1]`) | Yatış açısı |
| 6 | `tirmanma` | `oran` | `sin(γ)` (`[-1, 1]`) | Uçuş yolu eğim açısının sinüsü |
| 7 | `donus_hizi` | `°/s` | `/ 20.0` | Baş değişim açısal hızı |
| 8 | `ileri_ivme` | `g` | `× 1.0` | Eksenel ivmelenme |
| 9 | `gecen_sure` | `s` | `/ 600.0` (`0..1`) | Bölüm başından beri geçen zaman |
| 10 | `atis_bekleme` | `s` | `/ 10.0` (`0..1`) | İki atış arası kalan salvo bekleme süresi |
| 11 | `tetik_acik_mi` | `bayrak` | `0` veya `1` | Ateş maskesi açık mı |
| 12 | `atis_onay_sayaci` | `adım` | `/ 2.0` (`0..1`) | Ardışık "at" onay sayacı |
| 13 | `yakit_miktari` | `0..1` | `kalan / baslangic` | Kalan yakıt miktarı |
| 14 | `savas_irtifasina_gore` | `ft` | `(h − h_savas) / 10.000` | Savaş irtifasından sapma |
| 15 | `kendi_radar_gimbal_payim` | `oran` | `(own_gimbal − abs(ATA)) / own_gimbal` | `+1` tam burunda, `0` radar sınırı (crank), `< 0` radar dışı |

### 5.2. Düşman Uçak (`14 sayı`)

| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `gorunur_mu` | `bayrak` | `0` veya `1` | Sensörsüz modda hep `1` |
| 2 | `menzil` | `NM` | `/ 100.0` | Düşmana 3B mesafe |
| 3–4 | `ATA (sin, cos)` | `rad` | `sin(ATA), cos(ATA)` (`[-1, 1]`) | Kendi burnumdan düşmana açı |
| 5 | `irtifa_farki` | `ft` | `Δh / 10.000` | Düşman irtifa farkı |
| 6–7 | `TA (sin, cos)` | `rad` | `sin(TA), cos(TA)` (`[-1, 1]`) | Düşmanın burnunun bana açısı |
| 8 | `hiz` | `kt` | `/ 1000.0` | Düşman gerçek hava hızı (TAS) |
| 9 | `kapanma` | `kt` | `/ 2500.0` | İki uçak arası kapanma hızı |
| 10 | `menzil / Rmax_im` | `oran` | `min(R / Rmax, 5.0)` | Kendi WEZ azami menziline oran (kendi HUD DLZ) |
| 11 | `menzil / NEZ_im` | `oran` | `min(R / NEZ, 5.0)` | Kendi NEZ'ime oran (kendi HUD DLZ) |
| 12 | `dusman_donus_hizi` | `°/s` | `/ 20.0` | Düşmanın baş değişim açısal hızı (işaretli) |
| 13 | `dusman_dikey_hizi` | `oran` | `sin(γ_düşman)` (`[-1, 1]`) | Düşmanın tırmanış/dalış eğimi |
| 14 | `son_dusman_atisindan_sure` | `s` | `min(τ, 120.0) / 60.0` (`0..2.0`) | Düşmanın son atışından beri geçen süre |

### 5.3. Düşman Füzeleri (`4 yuva × 13 = 52 sayı` — sıralamasız → Attention Pooling)

| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `var_mi` | `bayrak` | `0` veya `1` | Bu yuvada havada füze var mı (`0` ise Attention maskeli) |
| 2 | `menzil` | `NM` | `/ 100.0` | Füzenin bana 3B mesafesi |
| 3–4 | `ATA (sin, cos)` | `rad` | `sin(ATA), cos(ATA)` (`[-1, 1]`) | Burnuma göre füzenin konumu |
| 5 | `irtifa_farki` | `ft` | `Δh / 10.000` | Füzenin irtifa farkı |
| 6 | `Mach` | `Mach` | `/ 4.0` | Füze hızı |
| 7 | `kapanma` | `kt` | `/ 2500.0` | Füzenin bana kapanma hızı |
| 8–9 | `goreli_hiz_yonu (sin, cos)` | `rad` | `sin(ψ_m − ψ_own), cos(ψ_m − ψ_own)` | Füzenin burnumuza göre göreli uçuş yönü |
| 10 | `los_rate` | `°/s` | `clip(λ̇ / 10.0, -3.0, 3.0)` | Görüş hattı açısal hızı (`≈ 0`: çarpışma rotası) |
| 11 | `atistan_gecen_sure` | `s` | `min(τ, 120.0) / 60.0` (`0..2.0`) | Füzenin atılmasından beri geçen süre |
| 12 | `fuze_ivmesi` | `g` | `clip(a_m / 20.0, -2.0, 2.0)` | Füzenin hız değişimi (`+`: motor yanıyor, `−`: enerji kaybı) |
| 13 | `pitbull_mu` | `bayrak` | `0` veya `1` | Aktif arayıcı açık mı (RWR ikazı) |

### 5.4. Füze Sayıları (`4 sayı`)

| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `rafimda_hazir` | `adet` | `/ 6.0` | Atılmaya hazır kendi füzem |
| 2 | `dusmanin_attigi` | `adet` | `/ 6.0` | Düşmanın toplam attığı füze |
| 3 | `havada_dusman_fuzesi` | `adet` | `/ 6.0` | Havadaki düşman füzesi |
| 4 | `havada_kendi_fuzem` | `adet` | `/ 6.0` | Havadaki kendi füzem |

### 5.5. Kendi Füzelerim (`4 yuva × 8 = 32 sayı` — sıralamasız → Attention Pooling)

| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1 | `var_mi` | `bayrak` | `0` veya `1` | Bu yuvada havada kendi füzem var mı (`0` ise Attention maskeli) |
| 2 | `Mach` | `Mach` | `/ 4.0` | Füzemin hızı |
| 3 | `gudumlu_mu` | `bayrak` | `0` veya `1` | Datalink veya seeker güdümü aktif mi |
| 4 | `pitbull_mu` | `bayrak` | `0` veya `1` | Aktif arayıcıya geçti mi |
| 5 | `hedefe_menzil` | `NM` | `/ 100.0` | Füzemin hedefe 3B mesafesi |
| 6 | `hedefe_kapanma` | `kt` | `/ 2500.0` | Füzemin hedefe kapanma hızı |
| 7 | `hedefe_kalan_sure` | `s` | `min(TTI, 120.0) / 60.0` (`0..2.0`) | Füzemin hedefe varış süresi (F-16 HUD `T##`) |
| 8 | `pitbulla_kalan_sure` | `s` | `min(t_pitbull, 120.0) / 60.0` (`0..2.0`) | Pitbull'a kalan süre (F-16 HUD `A##`; `pitbull` ise `0`) |

### 5.6. Geçmiş (`9 + 3 = 12 sayı`)

| # | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---|---|---|---|---|
| 1–9 | `son_manevra` | `one-hot` | `0` veya `1` (`9` kanal) | Önceki adımda seçilen manevra |
| 10–12 | `son_itki` | `one-hot` | `0` veya `1` (`3` kanal) | Önceki adımda seçilen itki |

---

## 6. Eğitim Planı

- **Tür:** `standart_skate` Taklit (`BC`) + 6'lı `BC-IOSM` Rakip Takımı → Kritik Ön-Isıtma → `IOSM + PFSP + 6 C++` Çapalı 2D PPO
- **C++ Öğretmen / Rakip Motoru:** `projects/otopilot_cpp_multi_pilot/otopilot_bridge.dll` (`6` pilot tipi, `--2d` zarfı: `max_thr = 0.50`, `max_g = 4.0`, sabit `10.000 m`)
- **Başlangıç Geometrileri (`10 km`):** `30–65 NM` mesafe, kafa-kafaya + sol/sağ çapraz açılar + hafif hız/enerji farkları

| # | Aşama | Tür | Öğretmen / Rakip(ler) & Oran | Miktar | Geçiş / Bitiş Şartı |
|---|---|---|---|---|---|
| **0** | Nicemleme Kapısı | Doğrulama | Kuantize `standart_skate` (`turns 4g`, `2.0 s`, `2-adım ateş`) vs. 6 C++ pilotu | `60` maç | Temiz crank/savunma ve makul hayatta kalma; ciddi kayıp yok |
| **1a** | 6'lı `BC-IOSM` Rakip Takımı | Gözetimli (`BC`) | 6 C++ pilotunun her biri (`jitter = 0.0`) için ayrı BC ağı (`~400` uçuş/pilot) | `6 × 3 = 18` kopya (`ep2–3` acemi, `ep8–10` orta, `ep25` usta) | 6 stilin kademeli, vurulabilir sinir ağı rakipleri hazır |
| **1b** | Ana Ajan `BC` Ön-Eğitimi | Gözetimli (`BC`) | Mavi: tek öğretmen `standart_skate` (`jitter = 0.0`, `%8` DART gürültüsü) · Kırmızı: 6 C++ pilotu (`jitter = 0.08`) | `1.500` uçuş (`~200k–250k` karar) | `60` maçlık ana sınavda çakılmasız, temiz crank/savunma + BVR-Viewer onayı |
| **2** | Kritik Ön-Isıtma | PPO (aktör donuk) | `IOSM` + 6 C++ karışımı | `50.000` karar | Değer ağı `V(s)` kararlı hâle gelir |
| **3** | 2D PPO + Çapalı Self-Play | PPO (`PFSP` + `KL-çapası`) | **`%45` Gerçek 6 C++ (`jitter = 0.08`)** · **`%35` 6'lı `BC-IOSM` (18 rakip, `%50` det)** · **`%20` Self-Play (`PFSP`, kalite kapılı `hay ≥ %65, ödül ≥ -0.60`)** | `1M–3M` karar (`KL β: 0.06 → 0` ilk `500k`) | Her `50k` mini-sınav + her `250k` tam karne + Bölüm 7 mezuniyet eşiği |

- **Ateş etiketi (Aşama 0, 1a ve 1b):** C++ ateş ettiği tick'te hemen atar; ajan art arda `2 adım` "at" ister. C++'ın atışı
  **2 adımlı onaylanmış gibi** etiketlenir:
  - **BC verisi (1a, 1b; kayıt sonrası):** C++'ın ateş ettiği karar adımı `k` ise `k − 1` ve `k` adımları "at" etiketlenir; böylece
    ajanın atışı C++ ile aynı adımda çıkar. `k − 1`'de tetik kapalıysa (o adımda "at" seçilemez) `k` ve `k + 1` etiketlenir (atış `2 s` gecikir).
  - **Kuantize öğretmen (Aşama 0; uçuş sırasında):** Geriye bakılamadığı için C++'ın ateş kararı `k` ve `k + 1` adımlarında "at" olarak
    uygulanır (atış `2 s` gecikir).
  - Ateş kafası yalnız **tetik açıkken** öğrenilir (kilitli adımlarda ateş kaybı yok); seyrek olan "at" etiketi ağırlıklandırılır.

---

## 7. Değerlendirme Ölçütleri

Her ara kontrolde (`BC`, `250k`, `500k`, …, `3M`) **birebir aynı sabit senaryolarla (`10 km`, `jitter = 0`, sabit tohumlar)** 4 katmanlı ölçüm yapılır:

1. **Ana Sınav — `60` Maçlık Gerçek C++ Karnesi:**
   - **6 gerçek C++ pilotu** (`standart_skate`, `kisa_skate`, `banzai`, `uzun_skate`, `flank_notcher`, `tuzak_kacan`) × **10 sabit başlangıç kombinasyonu** (`30 / 45 / 60 NM`, kafa-kafaya + sol/sağ çapraz + açısal avantaj/dezavantaj).
   - **Metrikler (genel + 6 pilot kırılımı):** `Düşürme%` · `Hayatta Kalma%` · `Takas%` · `Berabere%` · `Ölüm%` · `Ortalama Atış` · `Füze Verimi (düşürme/atış)` · `Ortalama Süre` · `Ortalama Ödül`.
2. **İlerleme Nabzı — `30` Maçlık `IOSM-Orta` Karnesi:**
   - 6 `IOSM-Orta` BC rakibi × 5 sabit kombinasyon (özellikle ilk `500k` kararda öldürme becerisinin tırmanışını ölçer).
3. **Elo Sıralaması:**
   - Eğitim kontrol noktaları (`BC`, `500k`, `1M`, `1.5M`, `2M`, `2.5M`, `3M`) + 6 gerçek C++ pilotu aynı Elo tablosunda.
4. **BVR-Viewer & Telemetri Uçuş Denetimi:**
   - Her rakip tipinden 1–2 kayıt açılır: düz uçuş/dönüş dengesi (zikzak yok, sol/sağ dengeli), gaz (`0.10 / 0.30 / 0.50`) ve `Mach` yönetimi, tehditsiz datalink koparma `≈ 0`, gerçek `Crank → Pitbull → Out/Drag → Recommit` ve yakın bitiricilik kontrol edilir.

### Mezuniyet (Başarı) Eşiği (`ajan_v5.0`)
- **`IOSM-Orta` (30 maç):** `≥ %65` düşürme, `≤ %15` ölüm.
- **Gerçek 6 C++ (60 maç):** Genel net skor pozitif (`düşürme > ölüm`), `standart_skate`'e karşı en az başa baş veya üstün, `banzai` ve `kisa_skate`'e karşı belirgin galibiyet.
- **BVR-Viewer denetimi:** Temiz, hilesiz, gerçekçi 2D BVR uçuşu.

---

## 8. Aşama 2 & Aşama 3 Çalışma Akışı ve Değerlendirme Mantığı

### Neden `30 IOSM-Orta (ep10)` Ara Değerlendirmesi Var?
- Gerçek 6 C++ pilotu (`banzai` hariç) çok katı ve disiplinli savunma yapar; `bc_init` bile onlara karşı `%13.3` düşürme / `%86.7` beraberlik alır.
- PPO'nun ilk `250k–750k` adımlarında ajan yeni saldırı geometrileri öğrenirken gerçek C++ barajını hemen kıramayabilir.
- **`IOSM-Orta` (`ep10`, 6 stil × 5 geometri = 30 maç)** aynı 6 taktiği uygulayan ama küçük hatalar yapan vurulabilir sinir ağı rakipleridir; bu yüzden **"İlerleme Nabzı"** görevi görerek öldürme becerisinin erken tırmanışını ölçer.

### Son Aşama (Aşama 2 + Aşama 3: PFSP Self-Play + IOSM + C++) Adım Adım Akışı
1. **Aşama 2 — Kritik Ön-Isıtma (`50.000` karar, ~10 dk):** `bc_init.zip` yüklenir; **aktör ağı dondurulur**, yalnızca kritik ağı `V(s)` eğitilir. Amaç, ödül fonksiyonunu hiç görmemiş `bc_init`'in PPO'ya rastgele `V(s)` ile girip ilk güncellemelerde dev gürültülü avantajlarla aktörü bozmasını önlemektir.
2. **Aşama 3 — Paralel Veri Toplama (`14` ortam × `512` karar = `7.168` karar / rollout):**
   - Her maç başında rastgele 2D başlangıç geometrisi (`30–65 NM`, çapraz açılar, hız farkı) ve rakip havuzundan bir rakip seçilir:
     - **Gerçek 6 C++ (`jitter=0.08`)** — gerçek BVR kurallarına çapa,
     - **18 `BC-IOSM` (`ep3/ep10/ep25`)** — acemi–orta–usta merdiveni,
     - **Self-Play Havuzu (`sp_*k.zip`)** — ajanın kendi geçmiş dondurulmuş kopyaları.
   - **PFSP ağırlıklandırması:** Her rakibe karşı EMA galibiyet oranı (`pfsp_stats.json`) tutulur; seçim ağırlığı `(1 - galibiyet_oranı)^1.5 + 0.15` ile zor rakiplere öncelik verir.
3. **PPO + KL-Çapası Güncellemesi:** `7.168` karar dolunca GAE avantajları hesaplanır; `256`'lık mini-yığınlarla `10` epoch boyunca politika ve kritik güncellenir. Donuk `bc_init` referansına karşı `D_KL(manevra) + 0.15·D_KL(itki) + 0.05·D_KL(ateş)` cezası `kl_beta` katsayısıyla kayıp fonksiyonuna eklenir.
4. **Periyodik Kontrol Noktası (`250k` adım):** Model kaydedilir, 60 C++ + 30 IOSM-Orta deterministik sınavı koşulur, her C++ rakibinden 2 geometri (`30nm_headon` + `50nm_cross_r`) sonuç etiketli BVR-Viewer kaydı olarak `recordings/ajan_v5/<koşu>/ppo_<adım>k/` altına yazılır ve `rapor.html` + `konsol.txt` güncellenir.
5. **Yeniden Kullanım:** Gözlem (`tam-1`, 129), eylem (`[9×3×2]`) ve fizik değişmediği sürece 18 `BC-IOSM` modeli ve `bc_init.zip` sonraki 2D sürümlerde (`v5.1` vb.) tekrar eğitilmeden doğrudan yeniden kullanılır.

---

## 9. Sapmalar, `v5.0` Sonuçları ve `v5.1` Revizyonu

### `ajan_v5.0` Sonuç Özeti (`2.39M` adımda analize alındı)
- **Aşama 0 (Nicemleme Kapısı):** 60 C++ maçında `%16.7` düşürme (`banzai`: `%100`), `%0.0` ölüm, `%83.3` berabere.
- **Aşama 1 (`bc_init.zip`, 1500 uçuş, `414.624` karar):** Doğrulama dönüş `%95.4`, itki `%100`, ateş `%98.6` (recall `%95.5`); Elo `1526.8` (5. sıra, `cpp:standart_skate = 1500.0` üstünde); 60 C++ sınavında **`%13.3` düşürme, `%0.0` ölüm, `%86.7` berabere** (`ort. ödül -0.81`, `ort. 1.09 Mach`).
- **Aşama 3 (`v5_0` PPO, `250k → 2.25M`):**
  - `250k` adımında C++ vurulma oranı `%0.0 → %73.3`'e fırladı; `2.25M`'de `%15.0` düşürme, **`%76.7` vurulma**, `%8.3` berabere (`ort. ödül -1.05`, `ort. 0.98 Mach`, `3.35` atış/maç, `Pk %4.5`, `%41.0 Sol / %28.1 Sağ` asimetrisi).
- **Tespit Edilen 5 Kök Neden:**
  1. **Beraberlik ≈ Ölüm ödül tuzağı:** 600 sn berabere kalmak (`-0.45 vuramama - 0.45 zaman - 0.15 PBRS ≈ -1.07`) ile erken ölmek (`≈ -1.15 .. -1.35`) arasında neredeyse hiç ödül farkı kalmadı; `501k` (`%48.3` ölüm) ile `2250k` (`%76.7` ölüm) neredeyse aynı ödülü aldı (`-1.04` vs `-1.05`).
  2. **PBRS truncation hatası (`reward.py`):** Süre dolumunda (`no_kill`) `Φ_after` sıfırlandığı için 600 sn hayatta kalan maçlara fazladan `≈ -0.07` ceza yazıldı.
  3. **PFSP Self-Play havuzu zehirlenmesi:** İlk `100k–200k`'da savunması bozulan kopyalar koşulsuz `%45` ağırlıklı havuza girdi; ajan kendi kopyalarını `%80–99.8` yenerken gerçek C++'lara `%0–9` skor aldı.
  4. **Zayıf KL çapası (`0.02`, `300k`) + yüksek `lr` (`3e-4`) + yüksek `ent_coef` (`0.004`):** BC savunma reflekslerini ilk `100k`'da dağıttı, `%4` gereksiz `rölanti` itkisi ve `-0.11 Mach` enerji kaybı üretti.
  5. **Eğitim–sınav rakip farkı:** IOSM/SP rakipleri eğitimde yalnız stokastik (`deterministic=False`) uçtuğu için sınavdaki sertlikten yumuşak kaldı.

### `ajan_v5.1` Düzeltme Paketi *(Mevcut kodda uygulandı; `bc_init.zip` ve 18 `IOSM` modeli yeniden kullanılır)*

| Bileşen | `v5.0` | `v5.1` | Amaç |
|---|---|---|---|
| **Terminal Ödül** | `hit=-1.00`, `trade=-0.65`, `no_kill=-0.45` | `hit=-1.60`, `trade=-0.85`, `no_kill=-0.20` | Hayatta kalma ile vurulma arasında ~1.3 puanlık net ayrım |
| **Zaman Cezası** | `idle_step=-0.0015` | `idle_step=-0.0004` | Savunmayı cezalandırmadan pasif barışı engelleme |
| **PBRS Truncation** | `is_episode_over` → `Φ=0` | Yalnız gerçek bitişte (`terminated`) `Φ=0` | Bölüm 3C uyumu; berabere maçtan haksız ceza kesilmemesi |
| **PPO & KL-Çapası** | `lr=3e-4`, `kl=0.02 → 0 (300k)`, `ent=0.004` | `lr=1e-4`, `kl=0.12 → 0.01 (800k)`, `ent=0.0015` | BC savunmasını koruyarak kontrollü saldırı öğrenme |
| **Self-Play Kapısı** | Her `100k`'da koşulsuz havuza ekle | Yalnız 250k C++ sınavında `hayatta ≥ %65` ve `ödül ≥ -0.60` (veya `bc_ref - 0.10`) ise ekle | Zayıf kopyaların havuzu zehirlemesini önleme |
| **Rakip Oranı & Modu** | `%45 SP / %30 IOSM / %25 C++` (hep stokastik) | `%45 C++ / %35 IOSM / %20 SP`, IOSM/SP `%50` deterministik | Gerçek C++ çapasını güçlendirme ve eğitim–sınav farkını azaltma |

### `ajan_v5.1` Sonuç Özeti (`501k` adımda test tamamlandı)

| Kontrol Noktası | C++ Düşürme | C++ Ölüm | C++ Berabere | Ödül | Atış | Pk | Pitbull | NEZ | Kurtulma | Mach | IOSM Düş/Ölüm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BC Başlangıç** | `%13.3` | `%0.0` | `%86.7` | `-0.23` | `2.03` | `%6.6` | `%84.4` | `%0.0` | `%100.0` | `1.09` | `%16.7 / %0.0` |
| **v5_1 @ 250k** | `%16.7` | `%1.7` | `%81.7` | `-0.21` | `2.28` | `%7.3` | `%89.1` | `%0.0` | `%99.4` | `1.06` | `%10.0 / %3.3` |
| **v5_1 @ 501k** | `%15.0` | `%5.0` | `%80.0` | `-0.28` | `1.97` | `%7.6` | `%80.5` | `%1.7` | `%97.2` | `1.13` | `%10.0 / %3.3` |

- **Çözülenler:** `v5_0`'daki çöküş tamamen bitti (`%97.2` füze kurtulma, `1.13 Mach`), hem `sp_250k` hem `sp_501k` Self-Play kalite kapısından temiz geçti, ateş kafası uyandı (`KL(ateş): 0.026 → 0.319`, ateş özgüveni `P90: %17.5 → %91.1`, yakın `P(at): %7.8 → %18.2`, ilk `NEZ` atışları `%1.7`).
- **Kalan 2 Tıkanma ve Uçuş Kaydı Analizi (`recordings/ajan_v5/v5_1/ppo_501k`):**
  1. **`v5_env.py` `truncated=True` Bootstrap Kaçağı (Kod Hatası):** Kayıtlarda `banzai` kazanırken `V(s) → +0.91`, `flank_notcher` ölürken `V(s) → -0.98` doğru çalışsa da 600s berabere maçlarında `V(s)` `-2.61`'e çakılıyordu (`no_kill=-0.20` üstüne SB3 bootstrap eklenince `V(s_600) → -40` sonsuz döngüsü). Bu hata `v5_2` öncesi kapatıldı.
  2. **Manevra kafası BC'ye kilitli:** `501k`'da `KL(dönüş) = 0.101`, `BC_fark = %4.1 / %6.9` (sağlıklı keşif bandı `%15–55`), `Tanh` doygunluğu `%71.0`.
  3. **`flank_notcher` ölüm otopsisi (`30nm_headon`, `t=219.4s`):** Yeni uyanan ateş kafası düşman füzesi havadayken `23.5 NM`'den açgözlü 2. atış yaptı; düşman füzesi Pitbull (`t=188.7s`) olduktan sonra kendi 2. füzesinin datalink'ini tutmak için 20 saniye geç soğuğa dönünce vuruldu.
  4. **`kisa_skate` / `tuzak_kacan` sonsuz kaçış (`Cold Drag`) ve 28 NM metronom dansı:** `kisa_skate_30nm`'de `t=136s`'de tehdit bitmesine rağmen `600s`'ye kadar 7.5 dk düz kaçtı (`%93.3` Cold, `1.28 Mach`); 5 savunmacı C++ pilotuna atılan `25/25` füze NEZ dışından (`23.5–31.1 NM`) atıldı. Bunlar BC'den miras alışkanlıklar olup `v5_2`'de ödül yaması yerine `LayerNorm + SiLU` + serbest manevra keşfiyle kırılması hedefleniyor.

### `ajan_v5.2` Revizyon Paketi *(Mevcut kodda uygulandı; mimari değiştiği için `bc_init.zip` ve 18 `IOSM` modeli mevcut `.npz` verilerinden yeniden eğitilir)*

| Bileşen | `v5.1` | `v5.2` | Amaç |
|---|---|---|---|
| **Ağ Mimarisi** | `Tanh` (normalizasyonsuz MLP + Attention) | **Saf `LayerNorm + SiLU`** (`LayerNormMlpExtractor` + `MaskedAttentionPool`) | `%71` Tanh doygunluğunu ve Kritik `V(s)` kaymasını/körlüğünü kökten çözmek |
| **KL-Çapası** | `0.12 → 0.01` (`800k`) | **`0.06 → 0.00` (`500k`)** | İlk `150–200k`'da savunmayı koruyup `500k`'ya gelmeden manevra keşfini serbest bırakmak |
| **Öğrenme Hızı & Entropi** | `lr=1e-4`, `ent=0.0015` | **`lr=1.5e-4`, `ent=0.002`** | Manevra kafasının yeni saldırı geometrileri denemesini hızlandırmak |
| **Gözlemlenebilirlik** | Yalnız `250k` tam sınav | **`50k` mini-sınav (`12` C++) + canlı `explained_variance` / `value_loss` / `clip_fraction` + 8 taktik fazlı röntgen** | Kritik kalibrasyonu ve politika değişimini erken yakalamak |
| **600s Bitiş (`v5_env.py`)** | `truncated=True` + `no_kill=-0.20` | **`terminated=bool(is_over)`, `truncated=False`** | SB3 bootstrap kaçağını (`V(s_600) = -0.20 + 0.995·V → -40`) tamamen kapatmak |

### `ajan_v5.2` 1M Sonuç Özeti (`1.003k` adımda tamamlandı)

| Kontrol Noktası | C++ Düşürme | C++ Ölüm | C++ Berabere | Ödül | Atış | Pk | Pitbull | Mach | Düz% | IOSM Düş/Ölüm | KL(dönüş) / BC_fark | `V(s)` (yok/var) | Sönük% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SiLU BC (0)** | `%16.7` | `%0.0` | `%83.3` | `-0.19` | `2.67` | `%6.2` | `%89.4` | `1.02` | `%49.8` | `%26.7 / %0.0` | `0.00 / %0` | `-0.21 / +0.11` | `%2.8` |
| **v5_2 @ 250k** | **`%18.3`** | **`%0.0`** | `%81.7` | **`-0.19`** | `3.40` | `%5.4` | `%89.7` | `1.06` | `%57.4` | `%16.7 / %0.0` | `0.16 / %5–9` | `-0.10 / -0.08` | `%2.7` |
| **v5_2 @ 501k** | `%5.0` | `%0.0` | `%95.0` | `-0.35` | `2.77` | `%1.8` | `%88.0` | `1.03` | `%52.0` | `%10.0 / %0.0` | `1.24 / %17–22` | `-0.14 / -0.12` | `%2.5` |
| **v5_2 @ 752k** | `%3.3` | `%0.0` | `%96.7` | `-0.37` | `2.47` | `%1.4` | `%90.5` | `0.96` | `%28.6` | `%3.3 / %6.7` | `7.14 / %53–57` | `-0.15 / -0.15` | `%2.3` |
| **v5_2 @ 1003k** | `%6.7` | `%3.3` | `%90.0` | `-0.38` | `2.30` | `%2.9` | `%94.2` | `0.97` | `%18.3` | `%16.7 / %0.0` | `10.44 / %78–64` | `-0.13 / -0.12` | `%2.3` |
| **v5_2 Final** | `%15.0` | `%3.3` | `%81.7` | `-0.27` | `2.40` | `%6.2` | `%93.1` | `0.97` | `%20.6` | `%6.7 / %3.3` | `10.46 / %77–66` | `-0.12 / -0.11` | `%2.3` |

- **Başarılar:** `LayerNorm + SiLU` (sönük nöron `%2.3`) ve `v5_env.py` `terminated=True` düzeltmesi (`V(s)` 1M boyunca `-0.10 .. -0.15` bandında, sıfır kaçak) tamamen çalıştı; `250k`'da ilk kez `flank_notcher` (`%10`) ve `uzun_skate` (`%10`) sıfır ölümle kırıldı; `1M` boyunca çöküş hiç yaşanmadı (`%0–3.3` ölüm).
- **Yeni Bulgu (`500k → 1M` Aşırı Savunmacı Yerel Optimum):** `kl_beta` `500k`'da `0.00`'a düşünce ajan `hit=-1.60` vs `no_kill=-0.20` (8× fark) altında sürekli dönüş (`Düz%: %57 → %18`, `KL(dönüş): 0.16 → 10.46`) ile `%90–97` beraberliğe kilitlenen aşırı güvenli bir kaçış politikasına kaydı. Sonraki adım (`v5_3`) için `kl_beta_min > 0` (ör. `0.01–0.02`) + beraberlik/ölüm dengesinin (`no_kill` veya `enemy_down`) yeniden ayarlanması değerlendirilecek.

- **Sonraki Büyük Sürüm Notu (3D):** `ajan_v5.2` 2D (`10 km`) mezuniyet eşiğini geçtikten sonra aynı `tam-1` gözlem düzeninden sıcak başlatmayla 3D (irtifa kafası + `--3d` C++ rakipler) denenebilir.
