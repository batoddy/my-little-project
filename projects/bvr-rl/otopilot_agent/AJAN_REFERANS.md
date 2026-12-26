# RL Ajanı Referans Belgesi (Girdi, Çıktı ve Ödül Havuzu)

Bu belge `otopilot_agent` ajanının güncel **gözlem uzayını (girdiler)**, **eylem uzayını (çıktılar)**, **ödül havuzunu** ve **müfredat özetini** tek yerde toplar.
Kaynak dosyalar: `common.yaml`, `env/observation.py`, `env/actions.py`, `env/reward.py`, `training/policy.py`, `packages/bvr-pilots/bvr_pilots/maneuvers.py`, `run.py`.

---

## 1. Girdiler (Observation Space — 80 Sayı, `bvr-gozlem-3`)

Ajan her **2 saniyede bir** (`decision_ticks: 24`, `1/12 s` tick) `float32[80]` vektörü alır (`turns`: 9 dönüş + 3 itki).
Füze yuvaları atış sırasına değil **tehlikeye** göre dolar: 1. tehdit yuvası her zaman bana en kısa sürede varacak füzedir.
Bitmiş füzeler yuva tutmaz, sonuçları sayılarda kalır.

| Blok | İndeks Aralığı | Boyut | Açıklama |
|---|---|---:|---|
| **Kendim** | `0 – 13` | 14 | Kendi uçağımın kinematiği, geçen süre, tetik/onay sayacı, yakıt, savaş irtifasına göre irtifa |
| **Düşman Uçak** | `14 – 27` | 14 | Görünürlük, menzil, ATA/TA, irtifa farkı, hız, kapanma, radar payı, 4 çekirdek DLZ oranı |
| **Düşman Füzeleri** | `28 – 47` | 20 (`2 × 10`) | En tehlikeli 2 düşman füzesi, TTI'ye göre sıralı (+ irtifa farkı) |
| **Füze Sayıları** | `48 – 51` | 4 | Rafımdaki hazır, düşmanın attığı, havadaki düşman füzesi, havadaki kendi füzem |
| **Kendi Füzelerim** | `52 – 67` | 16 (`2 × 8`) | Havadaki 2 füzem, hedefe kalan süreye göre sıralı (+ Mach, yenildi, pitbulla kalan menzil) |
| **Son Dönüş** | `68 – 76` | 9 | Bir önceki adımda seçilen dönüş eylemi (one-hot) |
| **Son İtki** | `77 – 79` | 3 | Bir önceki adımda seçilen itki kademesi (one-hot) |
| **Toplam** | `0 – 79` | **80** | |

### 1.1 Kendim (`0 – 13`, 14 sayı)

| İndeks | Ad (Rapor) | Hesap / Ölçek | Açıklama |
|---:|---|---|---|
| 0 | `ben: irtifa` | `altitude_ft / 40000` | MSL irtifa |
| 1 | `ben: Mach` | `mach / 2.0` | Mach sayısı |
| 2 | `ben: g` | `load_factor_g / max_g` | Anlık yük faktörü (`max_g = 9.0`) |
| 3 | `ben: yatış sin` | `sin(roll)` | Yatış açısı sinüsü (`+` sağa) |
| 4 | `ben: yatış cos` | `cos(roll)` | Yatış açısı kosinüsü |
| 5 | `ben: tırmanma` | `climb_sine` (`-1..1`) | Uçuş yolu açısının sinüsü (`+` tırmanma, `-` alçalma) |
| 6 | `ben: dönüş hızı` | `turn_rate_dps / 20.0` | Heading değişim hızı (`+` sağa) |
| 7 | `ben: ileri ivme` | `longitudinal_accel_g` | Gövde ekseni boyunca ivme (`+` hızlanıyor) |
| 8 | `ben: geçen süre` | `time_s / fire_time_limit_s` | Bölüm süresine göre ilerleme |
| 9 | `ben: atış bekleme` | `cooldown_rem / 10.0` (`0..1`) | Salvo bekleme süresinden kalan oran |
| 10 | `ben: tetik açık` | `0 / 1` | **`CAN_FIRE_INDEX`** — hazır füze + WEZ + gimbal + cooldown dolmuş |
| 11 | `ben: atış onay sayacı` | `streak / fire_confirm_steps` (`0..1`) | Ardışık ateş onay ilerlemesi (Guo 2026: `0.5` = önceki adımda `at` dendi) |
| 12 | `ben: yakıt oranı` | `fuel_kg / initial_fuel_kg` (`0..1`) | Kalan yakıt oranı |
| 13 | `ben: savaş irtifasına göre` | `(alt - savaş irtifası) / 10000` | `+` savaş irtifasının üstündeyim; savaş irtifası bölümün başlangıç irtifası |

### 1.2 Düşman Uçak (`14 – 27`, 14 sayı)

Düşman görünmüyorsa tamamı `0.0`.

| İndeks | Ad | Hesap / Ölçek | Açıklama |
|---:|---|---|---|
| 14 | `düşman: görünür mü` | `0 / 1` | Düşman görünür durumda mı |
| 15 | `düşman: menzil` | `range_3d_nm / 100.0` | 3B mesafe |
| 16–17 | `düşman: ATA sin / cos` | `sin/cos(ata)` | Burnuma göre düşman açısı (`0°` tam burunda, `+` sağda) |
| 18 | `düşman: irtifa farkı` | `(enemy_alt - own_alt) / 10000` | `+` düşman benden yüksekte |
| 19–20 | `düşman: TA sin / cos` | `sin/cos(ta)` | Düşmanın burnuna göre benim açım (`0°` burnu bende) |
| 21 | `düşman: hız` | `speed_kt / 1000.0` | Düşman hızı |
| 22 | `düşman: kapanma` | `closure_kt / 2500.0` | `+` yaklaşıyoruz, `-` uzaklaşıyoruz |
| 23 | `düşman: radar payı` | `(gimbal - |TA|) / gimbal` | `1` burnu tam bende, `0` gimbal sınırı, `< 0` beni radarında tutamıyor |
| 24 | `düşman: menzil / Rmax'ım` | `range / my_rmax_nm` (tavan 5) | `≤ 1.0` WEZ içi, küçüldükçe daha yakından atış |
| 25 | `düşman: menzil / NEZ'im` | `range / nez_nm(düşman, ben)` (tavan 5) | `≤ 1.0`: şimdi atarsam düşman out yapsa da kaçamaz |
| 26 | `düşman: menzil / düşmanın NEZ'i` | `range / nez_nm(ben, düşman)` (tavan 5) | `≤ 1.0`: düşman şimdi atarsa ben kaçamam |
| 27 | `düşman: menzil / MAR'ım` | `range / mar_nm(ben, düşman)` (tavan 5) | `≤ 1.0`: dönüp kaçma emniyetimi kaybettim |

NEZ / MAR: `packages/bvr-pilots/bvr_pilots/engagement.py`, C++ `engagement.cpp` ile aynı hesap.

### 1.3 Düşman Füzeleri (`28 – 47`, 2 yuva × 10 sayı)

Havadaki düşman füzeleri bana varma süresine (TTI) göre sıralanır; en tehlikeli 2 füze gözleme girer. Boş yuva `0.0`.

| Yuva İçi Sıra | Ad | Hesap / Ölçek | Açıklama |
|---:|---|---|---|
| 0 | `var mı` | `0 / 1` | Yuvada aktif tehdit var mı |
| 1 | `menzil` | `range_3d_nm / 100.0` | Füzenin bana 3B mesafesi |
| 2–3 | `ATA sin / cos` | `sin/cos(ata)` | Burnuma göre füze yönü |
| 4 | `irtifa farkı` | `(missile_alt - own_alt) / 10000` | `+` füze benden yüksekten geliyor (dalış enerjisi) |
| 5 | `Mach` | `mach / 4.0` | Füzenin anlık Mach hızı |
| 6 | `kapanma` | `closure_kt / 2500.0` | `+` yaklaşıyor, `-` uzaklaşıyor |
| 7 | `kalan süre` | `min(tti_s, 120.0) / 60.0` | Çarpmaya tahmini süre (tavan 120 s) |
| 8 | `pitbull` | `0 / 1` | Kendi aktif arayıcısıyla güdülüyor mu |
| 9 | `yenildi` | `0 / 1` | Füze benden yavaş ve bana yaklaşmıyor (kaçtığım sürece yetişemez) |

### 1.4 Füze Sayıları (`48 – 51`, 4 sayı, her biri `/ 6`)

| İndeks | Ad | Açıklama |
|---:|---|---|
| 48 | `sayı: rafımda hazır` | Atılmayı bekleyen füzelerim |
| 49 | `sayı: düşmanın attığı` | Bana atılan toplam füze sayısı (havada ya da bitmiş) |
| 50 | `sayı: havada düşman füzesi` | Şu an havadaki aktif düşman füzesi sayısı |
| 51 | `sayı: havada kendi füzem` | Şu an havadaki kendi füzem sayısı |

### 1.5 Kendi Füzelerim (`52 – 67`, 2 yuva × 8 sayı)

Havadaki füzelerim hedefe kalan süreye göre sıralanır (en yakın vuracak önde). Hedefe bağlı alanlar (4–7) yalnızca hedef görünüyorsa doludur.

| Yuva İçi Sıra | Ad | Hesap / Ölçek | Açıklama |
|---:|---|---|---|
| 0 | `var mı` | `0 / 1` | Yuvada havada füze var mı |
| 1 | `Mach` | `mach / 4.0` | Füzenin anlık Mach hızı |
| 2 | `güdümlü` | `0 / 1` | `datalink` veya `seeker` aktif mi (`0` ise inertial / kör) |
| 3 | `pitbull` | `0 / 1` | Aktif arayıcı devrede mi |
| 4 | `yenildi` | `0 / 1` | Füze hedeften yavaş ve yaklaşmıyor |
| 5 | `hedefe menzil` | `range_3d_nm / 100.0` | Füzenin hedefe mesafesi |
| 6 | `hedefe kalan süre` | `min(tti_s, 120.0) / 60.0` | Hedefe tahmini varış süresi |
| 7 | `pitbulla kalan` | `max(rng - 10 NM, 0) / 30` (tavan 1.5) | Füzenin pitbull olmasına kalan mesafe payı (`0` = pitbull oldu) |

### 1.6 Son Eylem (`68 – 79`, 12 sayı)
- **`68 – 76` (9 sayı):** Son adımda seçilen dönüş eyleminin one-hot vektörü (`sol 4g`, `sol 3g`, `sol 2g`, `sol 1.5g`, `düz`, `sağ 1.5g`, `sağ 2g`, `sağ 3g`, `sağ 4g`).
- **`77 – 79` (3 sayı):** Son adımda seçilen itki kademesinin one-hot vektörü (`rölanti`, `orta`, `askeri`).

---

## 2. Çıktılar (Action Space — `MultiDiscrete([9, 3, 2])`)

Ağ her 2 s adımda **üç ayrı başlık** üretir: `[dönüş (0..8), itki (0..2), ateş (0..1)]`.
Ağ mimarisi: `pi = [256, 256]`, `vf = [256, 256]` (`MaskedActorCriticPolicy`).

### 2.1 Dönüş Çıktısı (`0 – 8`, `turns`)

Ajan doğrudan **dönüş yönü + g sınırı** seçer (`TurnStep`, `bvr_pilots/maneuvers.py`).
- **Dönüş:** burnun 90° sağına ya da soluna hedef verilir, dönüş hızını g sınırı belirler (`1.5g` en hafif yatay dönüş).
- **Düz:** seçildiği anki burun yönünü tutar (g sınırı `3g`).
- **İrtifa:** her eylemde savaş irtifası (bölümün başlangıç irtifası) tutulur; ajan irtifa seçmez.

| No | Dönüş Adı | Yön / G Sınırı |
|---:|---|---|
| 0 | `sol 4g` | Sola, `4.0g` |
| 1 | `sol 3g` | Sola, `3.0g` |
| 2 | `sol 2g` | Sola, `2.0g` |
| 3 | `sol 1.5g` | Sola, `1.5g` |
| 4 | `düz` | Sabit yön (`3.0g`) |
| 5 | `sağ 1.5g` | Sağa, `1.5g` |
| 6 | `sağ 2g` | Sağa, `2.0g` |
| 7 | `sağ 3g` | Sağa, `3.0g` |
| 8 | `sağ 4g` | Sağa, `4.0g` |

Ölçüm (sim, `1_atis` başlangıcı, ~590 kt, 20 s): askeri güçte dönüş hızı 1,5 g `2,1°/s`, 2 g `3,2°/s`, 3 g `5,3°/s`,
4 g `7,8°/s`; 4 g'de hız 20 s'de ~35 kt düşer. Rölantide düz uçuşta hız 20 s'de ~80 kt düşer; aynı g'de daha yavaş uçak daha
hızlı döner (3 g rölanti `6,7°/s`). İrtifa her eylemde ~100 ft içinde kalır.

### 2.2 İtki (Gaz) Çıktısı (`0 – 2`)

Art yakıcı **yoktur**; ajan üç art yakıcısız kademeden birini seçer (`throttle_entropy_scale: 0.15`, yeni modelde `%75 askeri` başlangıç bias'ı):

| No | Kademe Adı | Gaz Değeri |
|---:|---|---:|
| 0 | `rölanti` | `0.10` |
| 1 | `orta` | `0.30` |
| 2 | `askeri` | `0.50` |

### 2.3 Ateş Çıktısı (`0 = atma`, `1 = at`)

- **Tetik Maskesi (`MaskedActorCriticPolicy`):** Gözlemdeki `CAN_FIRE_INDEX` (`10`) `0` ise `1 (at)` seçeneği ağ seviyesinde maskelenir. Tetik yalnızca şu 4 şart birlikte sağlanınca açılır:
  1. Rafta hazır füze var
  2. Düşman WEZ içinde (`in_wez`)
  3. Düşman radar gimbal sınırında (`|ATA| ≤ 60°`)
  4. Salvo bekleme süresi dolmuş (`fire_cooldown_s = 10.0 s`)
- **Ardışık Onay (`fire_confirm_steps: 2`):** Füzenin ateşlenmesi için ajanın **art arda 2 karar adımında** `at` demesi gerekir (tetik kilitlenirse sayaç sıfırlanır).
- **Sınav / Gerçek Kullanım:** Deterministik (`P(at) > %50` ise `at`); eğitimde PPO dağılımından örneklenir.

---

## 3. Ödül Havuzu (`common.yaml → reward`)

Toplam adım ödülü 15 kalemin toplamıdır (`gamma = 0.995`). Rapor grafiklerinde **6 grupta** toplanır: `sonuç`, `atış`, `pitbull`, `datalink`, `angajman`, `uçuş`.
Sonuç ödülleri baskın, ara ödüller yön verici: 7. aşamada uçuş başına ara ödül toplamı sonucun ~%30'u.

**Hesaplar** (2 s adım, `gamma 0.995`, bölümün ortasından bakan ajan): `0.995^50 = 0.78`, `0.995^200 = 0.37`, 200 adımın indirimli toplamı `126.6`.
- Sonuç sırası: düşürmek `+5` > sağ kalıp düşürememek `−1` > vurulmak `−5`; takas (ikisi de düşer) `0`.
- Risk oranı `(vurma − vuramama) / (vuramama − vurulma) = 6 / 4 = 1.5`: ajan düşürme şansının en çok 1.5 katı vurulma riskini kabul eder.
- Vurulmak (100 s sonra): `−5 × 0.78 = −3.9`. Süre dolana kadar kaçmak: `−0.017 × 126.6 − 1 × 0.37 ≈ −2.5`.
- Atmaya değen en düşük vuruş olasılığı: vuran atış `+5`, ıskalayan `−0.18` (ara ödülü iadeyle geri alınır; kıl payı kaçan `≈ −0.10`) → `p* ≈ %3.5`.
- Iskalayan hiçbir füze kâr bırakmaz: ara ödül (datalink + pitbull) iadeyle geri alınır, kıl payı kaçan füzede en çok `0.15` kalır.
  Eski hâlde (iade yok, pasiflik füze uçarken yok) 1.5×NEZ'den uzak ıskalayan atış `+0.12` kazandırıyordu (`donus_itki_atis_3`).

### 3.1 Olay ve Bölüm Sonu Ödülleri

| Kalem | Rapor Grubu | Değer | Ne Zaman Tetiklenir |
|---|---|---:|---|
| `vurma` (`enemy_down`) | sonuç | **`+5.00`** | Kırmızı düştüğünde (bir kez) |
| `vurulma` (`hit`) | sonuç | **`-5.00`** | Mavi vurulduğunda (bir kez) |
| `vuramama` (`no_kill`) | sonuç | **`-1.00`** | Bölüm bittiğinde mavi sağ ama kırmızı düşmediyse |
| `ıska` (`miss`) | atış | **`-0.10`** | Kendi füzem ıskaladığında (yalnız kırmızı hâlâ hayattaysa) |
| `iade` (`miss_refund`) | atış | **`−` toplanan** | Iskalayan füzemin topladığı datalink + pitbull ödülü geri alınır. Kırmızıya en yakın geçiş `≤ 0.25 NM`: iade yok (en çok `0.15` kalır), `≥ 2 NM`: tamamı, arası doğrusal. Bölüm bittiğinde havada kalan füzeler de ıskalamış sayılır (kırmızı düştüyse iade yok) |
| `pitbull` (`pitbull`) | pitbull | **`+0.06`** | Kendi füzem aktif arayıcıya (pitbull) girdiğinde (füze başı 1 kez) |
| `datalink kopması` (`datalink_lost`) | datalink | **`-0.25`** | Kendi füzemin datalink'i pitbull'dan önce koptuğunda (füze başı 1 kez) |

### 3.2 Atış Anı Ödülleri (Sim atışı kabul ettiğinde, füze başına)

| Kalem | Rapor Grubu | Değer | Ne Zaman Tetiklenir |
|---|---|---:|---|
| `atış` (`launch`) | atış | **`-0.10`** | Her fırlatılan füze için |
| `atış açısı` (`aligned_launch`) | atış | **`+0.02`** | Atış anında `|ATA| ≤ 15°` ise |
| `atış açısı` (`misaligned_launch`) | atış | **`-0.05`** | Atış anında `|ATA| > 15°` ise |

### 3.3 Adım Başı Ödüller (Bölüm devam ederken, her 2 s adımda)

| Kalem | Rapor Grubu | Değer | Ne Zaman Tetiklenir |
|---|---|---:|---|
| `datalink` (`datalink`) | datalink | **`+0.005`** | Datalink'le güdülen her füzem için (füze başı tavan `datalink_cap: 0.10`, ≈ 40 s); füze ıskalarsa iadeyle geri alınır |
| `uzaklaşma` (`retreat`) | angajman | **`-0.015`** | Havada hiç füze yokken düşmandan uzağa uçuyorsam (`|ATA| > 90°`); gelen füzeden drag ve pitbull sonrası dönüş serbest |
| `pasif` (`idle_step`) | angajman | **`-0.002`** | Her adımda (zaman maliyeti; `idle_exempt_in_flight: false`). Füze atmak da kırmızıyı ateşe kışkırtmak da saati durdurmaz |
| `manevra değişimi` (`maneuver_switch`) | uçuş | **`-0.01`** | Bir önceki adıma göre farklı dönüş seçildiğinde |
| `itki değişimi` (`throttle_switch`) | uçuş | **`-0.002`** | İtki kademesi değiştiğinde |
| `düşük enerji` (`low_energy`) | uçuş | **`-0.004`** | `Mach < 0.70` iken |

Kaldırılan kalemler: `düşman ıskası`, `yakın atış`, `radar` (yerine `uzaklaşma`), `art yakıcı` (art yakıcılı eylem yok; maliyet yakıtta), `MAR` (MAR içi en yüksek vuruş olasılığı bölgesi; risk vurulma cezasından öğrenilir).
Bilerek eklenmeyen: gelen füzeyi atlatma ödülü (kırmızıyı ateşe kışkırtmayı ödüllendirirdi; savunma `vurulma −5`'ten öğrenilir).

---

## 4. Müfredat ve Sınav Özeti (`run.py`)

- **Paralel Ortamlar:** `n_envs: 14` (`n_steps: 512`, `batch_size: 256`, `throttle_entropy_scale: 0.15`; 1–6. aşama `lr: 0.0003`, 7–8. aşama `lr: 0.00015`; 1–3 ve 7–8. aşama `ent_coef: 0.004`, 4–6. aşama `ent_coef: 0.008`; 1–3. aşama `fire_entropy_scale: 0.05`, 4–8. aşama `0.15`).
- **Doğrulama Sınavı:** 1–4. aşamalarda `12`, 6–8. aşamalarda `24` uçuş; hedef sınavı `target_exam.yaml`'daki `18` sabit uçuş (`7_normal_dusman_genel` kırmızısı; 40–90 NM × wez/dor/nez).
- **Bağımsız Nihai Test:** Her aşama sonunda `24` uçuş (`TEST_SEED = 5000`, 1–7. aşamalarda `best_model`, 8. aşamada `final_model`).

| Sıra | Aşama | Maks. Adım | Kırmızı Füze | Kırmızı Profili / Amaç |
|---:|---|---:|---:|---|
| 1 | `1_atis` | 200k | 0 | `ReactingPilot`: kovalar, mavinin füzesi gelince crank'le yana açılır → WEZ atış + crank ile destek |
| 2 | `3_savunma` | 200k *(sabit)* | 1 | `ShooterPilot`: 25–55 NM hemen atar, crank sonrası `recommit` → savun + karşı atış |
| 3 | `4_bvr_temel` | 300k | 2–3 | `pilot_temel`: `0.50–0.75 Rmax`, geç savunma (MAW %80), `double_shot=False` → BVR ilk atış + crank |
| 4 | `6_normal_dusman` | 800k | 2–5 | `pilot_v4.1` (`80 NM` kafa kafaya): profilli `wez/dor/nez`, `double_shot`, MAW %60, dinamik MAR |
| 5 | `7_normal_dusman_genel` | 800k | 4 | `pilot_v4.1` (`40–90 NM`, rastgele yön/irtifa/hız, 4v4 eşit; hedef sınavı çıtası) |
| 6 | `8_self_play` | 500k *(sabit)* | 4 | %70 geçmiş dondurulmuş modeller (`ModelPilot`, 7–8 havuzu) + %30 `pilot_v4.1` çapa |
