# Ajan Tarifi: `ajan_v6.0`

> **Durum:** Kilitli tasarım (uygulama öncesi) · **Yapılandırma:** [config.yaml](config.yaml)
> Sıfırdan eksiksiz `v6.0` tarifidir; tüm sensör fiziği, bilgi akışı, girdi/çıktı tabloları, ağ mimarisi, ödül, eğitim ve sınav kurallarını tek başına tanımlar.

---

## 0. Kimlik ve Soy Ağacı

| Alan | Değer |
|---|---|
| Ajan adı | `ajan_v6.0` |
| Durum | `kilitli tasarım (uygulama aşamasında)` |
| Tarih | `2026-12-31` |
| Depo / Dal | `workspace-sade` · `main` |
| Üzerine kurulduğu model | `Yok` *(sıfırdan; Aşama 1: 6 C++ öğretmeninden sensörlü sekans BC)* |
| Uçak profili | `F-16` (JSBSim F-16, art yakıcısız `throttle_mil = 0.50`, max `4g`, **AESA / MURAD tipi sensör kuralları** — Kızılelma geçişinde yalnızca uçak profili değişir) |
| Bilgi modeli | **Gerçekçi Kısmi Gözlem (POMDP, `gercekci_sensorler: true`)** — AESA radar (`62.23 NM`, `±60°`) + `110 NM` RWR + 5. nesil füze uyarısı (`motor_yanarken_yon` + Pitbull `M`) + sabit hızlı dead-reckoning |
| Boyut | **2D — sabit `10.000 m` (`32.808 ft`)** |
| Aktör Gözlem Sürümü | **`tam-2-sensor`** (`100` ham float: `48` düz + `4×5` füze uyarısı → Attention `16` + `4×8` kendi füzem → Attention `32` = **`96` özellik → `GRU(128)`**) |
| Kritik Gözlem Sürümü | **`state_truth`** *(yalnızca eğitimde!)* — `134` ham float (`129` tam harita + `5` sensör durum bayrağı → **`114` özellik → düz MLP**) |
| Hipotez | Gerçekçi AESA + 5. nesil IR-MAWS/RWR sensörleri altında, sade `GRU(128)` Aktör + Asimetrik Ayrıcalıklı Kritik + sensörlü IOSM/Self-Play ağırlıklı PFSP havuzu, düşman radardan çıktığında ve füze orta safhada sessizleştiğinde bile gerçekçi BVR zamanlaması, crank ve savunma öğrenebilir. |

---

## 1. Ajan (Algoritma ve Ağ Mimarisi)

### A. Asimetrik Tekrarlı Ağ Mimarisi (`RecurrentAsymmetricPolicy`)

```text
EĞİTİMDE:
  [AKTÖR — Yalnız gerçekçi sensör, sıfır hile]
    48 düz sensör girdisi ───────────────────────────────────┐
    4 × 5  aktif füze uyarısı (sırasız) ─► Attention (16) ───┼─► 96 ─► GRU(128) + LayerNorm ─► [h(128), x(96)] (224)
    4 × 8  kendi füzem        (sırasız) ─► Attention (32) ───┘                 │
                                                                               ▼
                                                                    pi_mlp [256, 256] (LayerNorm + SiLU)
                                                                               ▼
                                                                    Maskeli 3 Kafa: [9 manevra, 3 itki, 2 ateş]

  [KRİTİK — Yalnızca eğitimde; tam haritayı gören "koç", GRU yok]
    50 düz (45 gerçek + 5 sensör bayrağı) ───────────────────┐
    4 × 13 gerçek düşman füzesi (sırasız) ─► Attention (32) ─┼─► 114 ─► vf_mlp [256, 256] (LayerNorm + SiLU) ─► V(s)
    4 × 8  kendi füzem          (sırasız) ─► Attention (32) ─┘

TEST / SINAV / MAÇTA:
  Kritik kolu tamamen kaldırılır / çalıştırılmaz.
  Yalnızca Aktör (obs 100 + kendi GRU(128) hafızası h_t) uçar -> %100 gerçekçi, sıfır hile!
```

| Bileşen | Değer | Açıklama |
|---|---|---|
| Algoritma | `RecurrentKLAsymmetricPPO(PPO)` | SB3 `PPO` alt sınıfı (`learn()`, `SubprocVecEnv`, `.zip` kayıt SB3'ten; `collect_rollouts` + `train` sekanslı BPTT ve KL çapasıyla) |
| Aktör Hafızası | `nn.GRU(96, 128)` + `LayerNorm(128)` | Tek katmanlı GRU; bölüm başında (`reset` / `episode_start=True`) sıfırlanır. Skip bağlantısı `[h_t, x_t]` ile anlık kinematik doğrudan MLP'ye de akar |
| Füze Kodlayıcılar (Aktör) | `MaskedAttentionPool(5 → 16)` + `MaskedAttentionPool(8 → 32)` | Permütasyon değişmez (slot sırasından bağımsız); boş yuvalar (`var_mi = 0`) `−∞` maskeli |
| Aktör MLP | `[256, 256]` (`LayerNorm + SiLU`) | Çıkış `[9 manevra, 3 itki, 2 ateş]`; `obs[10] < 0.5` iken `at` logit'i `−1e8` maskeli |
| Kritik Ağı (Asimetrik) | `TruthAttentionExtractor (134 → 114)` + `[256, 256]` (`LayerNorm + SiLU`) | GRU kullanmaz çünkü `state_truth` tam Markov durumudur; `Explained Variance`'ı yüksek ve kararlı tutar. Testte hiç çalışmaz |
| Yardımcı Kayıp ($L_{\text{aux}}$) | **Kapalı (`0.0`)** | İlk sürüm sade tutulur; yalnızca ihtiyaç görülürse `v6.1`'de eklenir |

### B. PPO ve Eğitim Hiperparametreleri (`config.yaml → egitim`)

| Parametre | Değer | Açıklama |
|---|---|---|
| `karar_araligi_sn` | `2.0 s` (`24 tick × 1/12 s`) | Yeni komut üretme periyodu |
| `indirim_faktoru_gamma` | `0.995` | Gelecek ödül indirim faktörü (PBRS ile birebir aynı) |
| `gae_lambda` | `0.95` | GAE avantaj tahmini önyargı–varyans dengesi |
| `ppo_kirpma_araligi` | `0.20` | PPO politika güncelleme kırpma sınırı |
| `vf_coef` / `max_grad_norm` | `0.5` / `0.5` | Değer kaybı ağırlığı ve gradyan kırpma sınırı |
| `ogrenme_hizi` (`lr`) | `0.00015` (`1.5e-4`) | Adam öğrenme hızı |
| `kesif_entropi_katsayisi` | `0.002` | Kafa ağırlıkları: `manevra × 1.0`, `itki × 0.15`, `ateş × 0.05` |
| `paralel_ortam_sayisi` × `rollout_adimi` | `12 × 512` (`6.144` karar) | Rollout başına toplam karar |
| `gru_sekans_uzunlugu_adim` | `32` (`64 sn`) | Rollout `32`-adımlık ardışık şeritlere bölünür; şeritler karıştırılır, şerit içi zaman sırası korunur, `episode_start` anında `h_t` sıfırlanır |
| `mini_yigin_boyutu` / `epoch_sayisi` | `256` (`8` şerit) / `4` | GRU için mini-yığın başına `8 × 32 = 256` adım, `4` epoch |
| `kritik_on_isitma_adimi` | `50.000` karar | Aşama 2: Aktör + GRU donuk, yalnızca Kritik `V(s)` ısınır |
| `kl_capasi` (BC → PPO) | `0.06 → 0.00` (`500.000` karar) | Donuk `bc_init` GRU referansı aynı `32`-adımlık şeritte yürütülür; ilk `500k`'da BC savunmasını korur |

---

## 2. Ortam ve Gerçekçi Sensör Fizik Kuralları

### A. Dünya ve Uçuş Zarfı (`config.yaml → ortam`)

- **Simülatör:** `bvr-sim` (Python) + JSBSim F-16 · fizik adımı `1/120 s` · tick `1/12 s`
- **Uçaklar:** Mavi `F-16` · Kırmızı `F-16` *(her ikisinde de AESA / MURAD tipi sensör kuralları; Kızılelma geçişinde yalnızca `ucak_profili: kizilelma` değişir)*
- **İrtifa:** Sabit **`10.000 m`** (`32.808 ft`, 2D)
- **Başlangıç Menzili:** **`50–60 NM`** *(F-16 radar menzili `62.23 NM` → uçaklar kör başlamaz, `t = 0`'da doğrudan radarda görerek başlar)*
- **Füze:** `AIM-120C5` · Mavi `4` · Kırmızı `4` · Pitbull menzili `10.0 NM` · 1. kademe roket yanma süresi `burn_s`
- **Bölüm Süresi:** `900 s` tavan + **`winchester` erken bitiş** (iki tarafın rafta ve havada füzesi `0` ise bölüm anında biter)
- **Atış Kuralları:** Salvo bekleme `10.0 s` · Ardışık `2 adım` onay · Tetik yalnızca **aktif radar izi (`radar_tracked = 1`)** + WEZ + `±60°` gimbal + hazır füze + bekleme doluyken açılır (kör atış yasak).

### B. AESA Radar Kuralları (`bvr-sim/simulator/sensors/radar.py`)

| Kural | Formül / Değer | Açıklama |
|---|---|---|
| **Menzil** | $R_{\text{det}}(\sigma) = 70 \cdot (\sigma / 3.2)^{0.25}$ | F-16 (`σ = 2.0 m²`): **`62.23 NM`** · Kızılelma (`σ = 0.5 m²`, ileride): `44.10 NM` |
| **Görüş Alanı (Gimbal)** | Azimut `±60°`, Yükseliş `±60°` | Roll-stabilize burun eksenine göre; crank sınırı |
| **Tarama Hızı (`scan_period_s`)** | **`0.0 s`** (anlık) | AESA / MURAD elektronik tarama — mekanik çanak gecikmesi yok |
| **Look-Down Notch** | `target.alt < own.alt − 300 m` **ve** $\|v_{\text{hedef}} \cdot \hat{u}_{\text{LOS}}\| < 15\text{ kt}$ | `300 m` eşik sayesinde 2D sabit 10 km'de ±10–50 m otopilot salınımı yanlış notch üretmez; 3D'de gerçek aşağı-bakış notch otomatik çalışır |
| **Füzeler Radarda** | **Görünmez** | OPRF (`ORDNANCE` filtresi) ve DCS F-16C standardı |
| **Ölçüm Gürültüsü** | **Yok (`0.0`)** | Saf kısmi gözlemlilik, deterministik test ve tekrarlanabilirlik |
| **Füze Datalink'i** | `launcher.radar.sees()` | Hedef `±60°` ve `62.23 NM` içindeyken kendi füzemize `datalink` gider; dışına çıkınca füze `inertial` kipine düşer |

### C. Düşman Uçak RWR Kuralları (`packet["rwr"]`)

- **Koşul:** Karşı uçak hayatta **ve** mesafe $d \le \mathbf{110.0\text{ NM}}$ **ve** biz karşı uçağın radar görüş konisi (`±60°`) içindeyiz.
- **Verilen bilgi:** **YALNIZCA 360° kerteriz (`bearing_deg`).** Mesafe, hız, irtifa, yönelim veya Rmax **ASLA verilmez.**
- **Faydası:** Düşman radardan çıksa (ör. biz 90° döndük, düşman arkamızda kaldı) bile burnu bize dönükse RWR bize yönünü gösterir; ayrıca ileride Kızılelma (`44.1 NM` radar) fazında da `50–60 NM`'de yön farkındalığı sağlar.

### D. 5. Nesil Gelen Füze Uyarı Kuralları (`packet["warnings"]` — Sıfır Ground-Truth Sızıntısı!)

| Füze Safhası | Fiziksel Koşul | `packet["warnings"]` İçeriği | Ajanın Bildiği |
|---|---|---|---|
| **1. Boost (Motor Yanarken)** | `m.time_s <= burn_s` ve $d \le \mathbf{30.0\text{ NM}}$ | `source = "maw_boost"`, `bearing_deg`, `is_active = False`, **`kinematics = None`** | **YALNIZCA yön (`bearing_deg`)** + `pitbull = 0` *(mesafe, hız, Mach, ivme YOK!)* |
| **2. Orta Safha (Motor Söndü)** | `m.time_s > burn_s` ve pitbull değil | **BOŞ (`[]`)** | **SESSİZ / GÖRÜNMEZ!** *(Ajan boost uyarısını ve geçen süreyi GRU hafızasıyla taşır)* |
| **3. Pitbull (`< 10 NM` Aktif)** | `m.seeker.mode == "seeker"` | `source = "rwr_active"`, `bearing_deg`, `is_active = True`, **`kinematics = None`** | **YALNIZCA yön (`bearing_deg`)** + `pitbull = 1` + bu uyarının kaç saniyedir çaldığı |
| **3b. Pitbull Kaybı (Notch/FOV)** | Füze pitbull ama `seeker.mode == "none"` | **BOŞ (`[]`)** | RWR `M` alarmı söner |

- `events` içindeki `missile_launch_warning` olayı `gercekci_sensorler: true` iken yalnızca boost/WVR menzilinde ve `bearing_deg` ile gönderilir; BVR'da sessiz sızıntı olmaz.

### E. Sabit Hızlı Dead-Reckoning (`Picture`) ve Kendi Füze Kuralı

- **Radar canlıysa (`radar_tracked = 1`):** `enemy_estimated` doğrudan o anki gerçek radar ölçümüdür (`age_s = 0`).
- **Radar kayıpsa (`radar_tracked = 0`, önceden görülmüşse):** Son bilinen konum (`p_son`) sabit son hız vektörüyle (`v_son`) düz ilerletilir:
  $$\hat{p}(t) = p_{\text{son}} + v_{\text{son}} \cdot \min(\text{age\_s},\; 30.0\text{ s})$$
  İrtifa, baş açısı ve hız son ölçümde korunur; `30 s` sonrası öngörü donar (harita dışına sapmaz).
- **Kendi füzelerim:** Uçağımız kendi attığı füzenin `slot`, `state`, `Mach`, `guidance_mode` ve `is_pitbull` durumunu bilir; ancak kendi füzemizin hedefe mesafesi, kapanması, `TTI` ve `pitbull_s` tahminleri **kesinlikle `enemy_estimated` (radar / dead-reckoning) üzerinden hesaplanır** — gerçek düşman konumundan asla hesaplanmaz.

---

## 3. Ödül Fonksiyonu (`config.yaml → odul`)

`v5.3` ile birebir aynı ödül yapısı korunur (temiz A/B karşılaştırması):

### A. Bölüm Sonu (Terminal)

| Sonuç | Değer | Açıklama |
|---|---:|---|
| Düşmanı düşürme (`dusmani_dusurme`) | `+1.00` | Mavi sağ, kırmızı vuruldu |
| Rafta kalan füze (`kalan_fuze_tasarrufu`) | `+0.04 / füze` | Yalnız düşmanı düşürme durumunda |
| Beraberlik / süre dolumu / winchester (`vuramama_beraberlik`) | `-0.40` | Kimse düşmedi |
| Takas (`takas`) | `-0.70` | İki taraf da düştü |
| Vurulma / çakılma (`vurulma_veya_cakilma`) | `-1.10` | Mavi düştü |

### B. Sürekli (Adım-Başı) & Olaylar

| Kalem | Değer | Koşul / Açıklama |
|---|---:|---|
| Geçen zaman (`bos_adim_cezasi`) | `-0.0004 / adım` | Pasif uçuşu engeller |
| Zarf güvenliği (`dusuk_enerji_cezasi`) | `-0.004 / adım` | Yalnız `< 0.50 Mach` altında |
| İlk Pitbull teşviki (`ilk_pitbull_odulu`) | `+0.02 / füze` | Kendi füzemiz ilk kez pitbull olunca tek seferlik (maks `+0.08`) |
| Sol ↔ sağ zikzak cezası (`sol_sag_zikzak_cezasi`) | `-0.001 / adım` | Doğrudan ters yöne sıçramada |

### C. Potansiyel — PBRS (`F = γ · Φ(s') − Φ(s)`)

- **Özgül Enerji:** $\Phi_{\text{enerji}} = 0.08 \cdot \text{clip}\big((h + v^2/(2g)) / 17000,\; 0,\; 1\big)$, $\gamma = 0.995$.
- $\Phi$ yalnızca **vurma / vurulma / takas** anında sıfırlanır; süre dolumu veya winchester'da sıfırlanmaz. Tüm bitişlerde `terminated = True, truncated = False` (bootstrap kaçağı kapalı).

---

## 4. Çıktı Kafaları (Eylem Uzayı)

**Toplam Yapı:** `[9 × 3 × 2]` *(MultiDiscrete — her 2.0 s'de 1 karar)*

| Kafa | Seçenek | Detay |
|---|---|---|
| **1. Manevra** | `9` (`turns`) | `sol 4g` · `sol 3g` · `sol 2g` · `sol 1.5g` · `düz` · `sağ 1.5g` · `sağ 2g` · `sağ 3g` · `sağ 4g` |
| **2. İtki** | `3` | `rölanti (0.10)` · `orta (0.30)` · `askeri (0.50)` *(art yakıcısız)* |
| **3. Ateş** | `2` | `atma (0)` · `at (1)` *(maskeli: `radar_tracked = 1` + WEZ + `±60°` gimbal + hazır füze + `10 s` bekleme dolmuşsa açılır; art arda 2 adım onay gerekir)* |

---

## 5. Girdiler (Gözlem Uzayı — `tam-2-sensor` ve `state_truth`)

### A. Aktör Gözlemi: `tam-2-sensor` (`100` ham float → `96` özellik → `GRU(128)`)

> `100` ham girdinin **tamamı** ağa girer (`15 + 18 + 20 + 3 + 32 + 12 = 100`).
> Sıralamasız `4 × 5 = 20` füze uyarısı Attention Pooling ile `16` sayıya, `4 × 8 = 32` kendi füzem `32` sayıya özetlenir → `48 + 16 + 32 = 96` vektör `GRU(128)`'e girer. **Sıfır ground-truth sızıntısı.**

#### 5.1. Ortam ve Kendi Uçağım (`[0..14]`, `15 sayı`)

| İndeks | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---:|---|---|---|---|
| `0` | `irtifa` | `ft` | `/ 40.000` | Deniz seviyesinden irtifa |
| `1` | `Mach` | `Mach` | `/ 2.0` | Anlık Mach sayısı |
| `2` | `g_yuku` | `g` | `/ profile.max_g` | Anlık normal yük faktörü |
| `3–4` | `yatis (sin, cos)` | `rad` | `sin(φ), cos(φ)` | Yatış açısı |
| `5` | `tirmanma` | `oran` | `sin(γ)` | Uçuş yolu eğim açısının sinüsü |
| `6` | `donus_hizi` | `°/s` | `/ 20.0` | Baş değişim açısal hızı |
| `7` | `ileri_ivme` | `g` | `× 1.0` | Gövde ekseni boyunca ivme |
| `8` | `gecen_sure` | `oran` | `time_s / duration_s` (`0..1`) | Bölüm ilerleme oranı |
| `9` | `atis_bekleme` | `oran` | `kalan_s / 10.0` (`0..1`) | Kalan salvo bekleme oranı |
| `10` | **`tetik_acik_mi`** | `bayrak` | `0` veya `1` (`CAN_FIRE_INDEX`) | Ateş maskesi açık mı (`radar_tracked = 1` şart!) |
| `11` | `atis_onay_sayaci` | `oran` | `streak / 2.0` (`0, 0.5, 1`) | Ardışık "at" onay sayacı |
| `12` | `yakit_miktari` | `oran` | `kalan / baslangic` (`0..1`) | Kalan yakıt oranı |
| `13` | `savas_irtifasina_gore` | `ft` | `(h − h_savas) / 10.000` | Sabit 2D irtifasından sapma |
| `14` | `kendi_radar_gimbal_payim` | `oran` | `(60 − \|est_ATA\|) / 60` | İz varsa gimbal payı (`+1` burunda, `0` sınırda, `<0` dışı); iz yoksa `0` |

#### 5.2. Düşman Uçak — Radar + Dead-Reckoning + RWR (`[15..32]`, `18 sayı`)

> `est_*` alanları: Düşman şu an radardaysa (`radar_tracked = 1`) **canlı radar ölçümüdür**; radardan çıktıysa (`radar_tracked = 0`) son bilinen konumun **sabit hızla düz tahminidir** (`≤ 30 s`). Hiç görülmediyse (`has_track_memory = 0`) `est_*` alanları `0.0`, `track_age_norm = 1.0` olur — ancak `rwr_*` alanları yine doludur.

| İndeks | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---:|---|---|---|---|
| `15` | `radar_tracked` | `bayrak` | `0` veya `1` | Düşman şu an aktif radar izinde mi? |
| `16` | `has_track_memory` | `bayrak` | `0` veya `1` | En az bir kez radarda görüldü mü? |
| `17` | `track_age_norm` | `oran` | `min(age_s / 30.0, 1.0)` | İz bayatlığı (`0.0` taze, `1.0` 30+ sn bayat veya hiç yok) |
| `18` | `est_menzil` | `NM` | `/ 100.0` | Canlı veya dead-reckoned 3B mesafe |
| `19–20` | `est_ATA (sin, cos)` | `rad` | `sin(ATA), cos(ATA)` | Kendi burnumdan tahminî düşmana açı |
| `21` | `est_irtifa_farki` | `ft` | `Δh / 10.000` | Tahminî irtifa farkı |
| `22–23` | `est_TA (sin, cos)` | `rad` | `sin(TA), cos(TA)` | Düşmanın tahminî burnunun bana açısı |
| `24` | `est_hiz` | `kt` | `/ 1000.0` | Düşmanın son bilinen gerçek hava hızı (TAS) |
| `25` | `est_kapanma` | `kt` | `/ 2500.0` | Tahminî kapanma hızı |
| `26` | `est_menzil / Rmax_im` | `oran` | `min(R / Rmax, 5.0)` | Kendi HUD azami atış menziline oran |
| `27` | `est_menzil / NEZ_im` | `oran` | `min(R / NEZ, 5.0)` | Kendi HUD kaçışsız bölgeye (NEZ) oran |
| `28` | `est_dusman_donus_hizi` | `°/s` | `/ 20.0` | Yalnızca ardışık iki canlı radar ölçümünden; kayıpta `0.0` |
| `29` | `est_dusman_dikey_hizi` | `oran` | `sin(γ_düşman)` | Düşmanın son bilinen tırmanış/dalış eğimi |
| `30` | **`rwr_dusman_aktif`** | `bayrak` | `0` veya `1` | Düşman radarı `110 NM` içinde bize bakıyor mu? |
| `31–32` | **`rwr_dusman_ata (sin, cos)`** | `rad` | `sin(ψ_rwr − ψ_own), cos(...)` | Düşman RWR sinyalinin kendi burnumuza göre yönü |

#### 5.3. Gelen Füze Uyarıları — 5. Nesil IR-MAWS + Pitbull RWR (`[33..52]`, `4 yuva × 5 = 20 sayı` → Attention Pool `16`)

> Sıradan bağımsızdır (permütasyon değişmez `MaskedAttentionPool`). Boş yuvalar `var_mi = 0` ile maskelenir. **Mesafe, Mach, ivme, irtifa, kapanma, LOS-rate kesinlikle YOKTUR.**

| Yuva İçi | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---:|---|---|---|---|
| `+0` | `var_mi` | `bayrak` | `0` veya `1` | Bu yuvada aktif uyarı var mı (`0` ise maskeli) |
| `+1` | `uyari_ata_sin` | `rad` | `sin(bearing − heading)` | Uyarının kendi burnumuza göre yönü (sin) |
| `+2` | `uyari_ata_cos` | `rad` | `cos(bearing − heading)` | Uyarının kendi burnumuza göre yönü (cos) |
| `+3` | `uyari_suresi` | `oran` | `min(age_s / 30.0, 1.0)` | Bu uyarının ilk duyulduğu andan beri geçen süre |
| `+4` | `pitbull_rwr_mi` | `bayrak` | `1.0` (`rwr_active`) / `0.0` (`maw_boost`) | Aktif radar arayıcı `M` mi, yoksa motor yanma (IR-MAWS) uyarısı mı? |

#### 5.4. Füze Sayıları (`[53..55]`, `3 sayı`)

| İndeks | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---:|---|---|---|---|
| `53` | `rafimda_hazir` | `adet` | `/ 6.0` | Atılmaya hazır kendi füzem |
| `54` | `havada_kendi_fuzem` | `adet` | `/ 6.0` | Havadaki kendi füzem |
| `55` | `aktif_uyari_sayisi` | `adet` | `/ 6.0` | Şu an aktif gelen füze uyarısı sayısı *(düşmanın toplam attığı bilinmez!)* |

#### 5.5. Kendi Füzelerim (`[56..87]`, `4 yuva × 8 = 32 sayı` → Attention Pool `32`)

| Yuva İçi | Girdi Adı | Birim | Normalizasyon / Ölçek | Açıklama |
|---:|---|---|---|---|
| `+0` | `var_mi` | `bayrak` | `0` veya `1` | Bu yuvada havada kendi füzem var mı (`0` ise maskeli) |
| `+1` | `Mach` | `Mach` | `/ 4.0` | Füzemin hızı |
| `+2` | `gudumlu_mu` | `bayrak` | `0` veya `1` | Datalink veya seeker güdümü aktif mi |
| `+3` | `pitbull_mu` | `bayrak` | `0` veya `1` | Aktif arayıcıya geçti mi |
| `+4` | `est_hedefe_menzil` | `NM` | `/ 100.0` | Füzemin **`enemy_estimated`** konumuna mesafesi |
| `+5` | `est_hedefe_kapanma` | `kt` | `/ 2500.0` | Füzemin **`enemy_estimated`** hedefine kapanma hızı |
| `+6` | `est_hedefe_kalan_sure` | `oran` | `min(TTI, 120) / 60` | Tahminî hedefe varış süresi (`T##`) |
| `+7` | `est_pitbulla_kalan_sure` | `oran` | `min(t_pit, 120) / 60` | Tahminî pitbull süresi (`A##`; pitbull ise `0`) |

#### 5.6. Son Eylem Geçmişi (`[88..99]`, `9 + 3 = 12 sayı`)

- `[88..96]`: `son_manevra` one-hot (`9` kanal)
- `[97..99]`: `son_itki` one-hot (`3` kanal)

### B. Asimetrik Kritik Gözlemi: `state_truth` (`134` ham float — Yalnızca Eğitimde!)

- **`[0..128]` (`129` float):** Tam harita (`tam-1` ile birebir aynı — düşman uçağın ve havadaki tüm düşman füzelerinin gerçek konum, hız, Mach, kapanma, LOS-rate, ivme, `dusmanin_attigi` ve `son_dusman_atisindan_sure` değerleri).
- **`[129..133]` (`5` float):** Aktörün o anki sensör görüş durumu (`radar_tracked`, `has_track_memory`, `track_age_norm`, `rwr_dusman_aktif`, `aktif_uyari_sayisi / 6.0`). Böylece Kritik aynı fiziksel tehlikede pilotun kör olup olmadığını da bilerek gerçek değeri hesaplar.
- `bvr-sim` paketine hiçbir hile eklenmez; `state_truth` yalnızca eğitim ortamı içinde `packets["blue"]` + `packets["red"]` birleştirilerek üretilir.

---

## 6. Eğitim Planı ve Rakip Havuzu (`config.yaml → rakipler`)

- **Başlangıç Geometrileri:** `10.000 m` sabit 2D, **`50–60 NM`** mesafe, `±35°` baş açısı, `280–315 m/s` hız.

| # | Aşama | Tür | Öğretmen / Rakip & Oran | Miktar | Çıktı |
|---|---|---|---|---|---|
| **1a** | 6'lı Sensörlü `BC-IOSM` Takımı | Sekans `BC` (`GRU`) | 6 C++ öğretmeni kendi tam bilgisiyle uçar; Mavi gerçekçi `tam-2-sensor` (`100`) sekansı + öğretmenin eylemi kaydedilir (`DART = 0.0`, `300` uçuş/pilot) | `6 × 3 = 18` sensörlü GRU model (`ep3 / ep10 / ep25`) | `ajanlar/ajan_v6/models/iosm/` |
| **1b** | Ana Ajan Sensörlü `BC` Ön-Eğitimi | Sekans `BC` (`GRU`) | Öğretmen: `standart_skate` (`DART = 0.08`) vs 6 C++ (`jitter = 0.08`), `1.500` uçuş (`seq_len = 64` eğitim) | `~350k–450k` karar | `ajanlar/ajan_v6/models/bc_init.zip` |
| **2** | Kritik Ön-Isıtma | PPO (Aktör+GRU donuk) | Asimetrik Kritik `V(s_truth)` eğitilir | `50.000` karar | `ajanlar/ajan_v6/v6.0/after_warmup.zip` |
| **3** | Sensörlü 2D PPO + PFSP | Sekanslı `PPO` (`32` adım) + `KL-çapası` | **`%20` Gerçek 6 C++** (`jitter = 0.08`) · **`%50` Sensörlü 6'lı `BC-IOSM`** (`ep3/10/25`, PFSP güçlü `ep25`'lere yoğunlaşır) · **`%30` Sensörlü Self-Play** (`PFSP`, kalite kapılı `hay ≥ %65, ödül ≥ -0.60`) | `1M` karar (`KL 0.06 → 0` ilk `500k`) | `ajanlar/ajan_v6/v6.0/checkpoints/` + `rapor.html` |

---

## 7. Değerlendirme Ölçütleri

Her kontrol noktasında (`BC`, `250k`, `500k`, `750k`, `1M`) sabit `50–60 NM` geometrilerle (`jitter = 0`):

1. **Ana Adil Sınav — `30` Maç Sensörlü `IOSM` (`ep10` / `ep25`):** İki taraf da `gercekci_sensorler: true` + `GRU(128)` ile uçar. Gerçek eşit şartlar BVR performansını ölçer.
2. **Stres Testi — `60` Maç Gerçek 6 C++:** Mavi sensörlü (`GRU`), Kırmızı C++ (`truth="all"`). Sensör kısıtlı ajanın tam bilgili kural motoruna karşı dayanıklılığını ölçer.
3. **Sensörlü Elo Ligi (`eval/elo.py`):** Tüm `v6` checkpoint'leri ve sensörlü IOSM'ler karşılıklı oynar (`gercekci_sensorler: true`).
4. **BVR-Viewer & Röntgen Denetimi:** Her checkpoint'te temsili C++ ve Self-Play maçları `"Ajan"` karar paneliyle kaydedilir; zikzak, enerji (`Mach`), erken pitbull, körken dönüş/savunma davranışı incelenir.

---

## 8. Zorunlu Doğrulama Kapıları (Eğitim Öncesi Birim Testleri)

1. **Füze Sızıntı Testi:** `gercekci_sensorler: true` iken boost (`≤ 10 s, ≤ 30 NM`) dışında orta safhada `warnings == []`; boost ve pitbull uyarılarında `kinematics is None` ve `flight_time_s is None`.
2. **RWR Testi:** `50–60 NM` ve `80 NM` başlangıçlarda düşman burnu `±60°` bize bakıyorsa `rwr` aktif ve yönü doğru; düşman `180°` arkaya dönünce `rwr` boş.
3. **2D/3D Notch Testi:** `10.000 m ± 150 m` farkta notch tetiklenmez (`asagi_bakis_notch_esigi_m = 300`); `500 m` aşağıda ve `< 15 kt` radyal hızda notch tetiklenir.
4. **Dead-Reckoning & Tetik Kilidi Testi:** Düşman `±60°` dışına çıkınca `radar_tracked = 0`, `tetik_acik_mi = 0`, konum sabit hızla ilerler ve `30 s` sonrası donar.
5. **Kendi Füze Sızıntı Testi:** Düşman radardan çıktıktan sonra keskin manevra yaptığında kendi füzemizin `est_hedefe_menzil` değeri yalnızca dead-reckoning tahminine göre değişir.
6. **GRU Bölüm Sınırı Testi:** `episode_start = True` adımında GRU hafızası sıfırlanır; önceki bölümden bellek sızmaz.
7. **Asimetrik İzolasyon Testi:** Test/çıkarım yalnızca `obs (100)` ve `h_t` ile çalışır (`state` gerektirmez).
8. **`v5` Geriye Dönük Uyumluluk Testi:** `gercekci_sensorler: false` iken tüm eski `v5` testleri ve `.zip` modelleri hatasız çalışır.
