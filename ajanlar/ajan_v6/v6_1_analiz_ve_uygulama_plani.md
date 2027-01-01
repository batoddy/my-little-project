# `ajan_v6.1` — Kapsamlı Kök Neden Analizi, Oyun-Teorik Sentez ve Uygulama Planı

**Tarih:** 2027-01-01  
**Kapsam:** `v5.2 / v5.3 / v6.0` beraberlik kilidinin tüm ampirik bulguları, `bvr-sim` fizik ve taktik doğrulamaları, oyun-teorik gerçeklik kontrolü, yeni **3 Katmanlı Sensör-Yerel IOSM Ekosistemi** ve `v6.1 → v6.2 → Kızılelma → 3D` için yapılacak tüm işler.

---

## 1. Kök Neden Analizi (Tüm Ölçümlerin Özeti)

### 1.1. Sistemik Beraberlik Kilidi (`%82–95`)
- **Ajan olmadan da oyun beraberliğe kilitli:** 6 C++ pilotunun kendi aralarındaki `120` maçının **`%92`'si berabere** bitiyor (`561` füzeden yalnızca `10` isabet; `10`'u da savunma yapmayan `banzai` maçlarında).
- **Sebep sensörler değil:** Tam bilgili (sensörsüz) `v5.2 / v5.3` koşularında da beraberlik oranı `%80–85` bandında kaldı:
  - `v5.3 @ 250k (KL=0.03)`: `C++60 %16.7 win / %1.7 loss`, `IOSM30 %10.0 win`.
  - `v5.3 @ 500k (KL=0.001)`: `C++60 %13.3 win / %3.3 loss`, `IOSM30 %20.0 win` (en iyi nokta).
  - `v5.3_devam (+250k, KL=0.000)`: KL sıfırlanınca politika çöktü (`eğitim win %18.8 → %8.1`, `hayatta kalma %98 → %82.5`, `mini_sinav win %0.0`, `BC_fark = %34.5`).
- **`v6.0` (5. nesil sensörlü GRU + Asimetrik Kritik) davranışı:**
  - Ajan ilk `90` saniyede `38–26 NM` mesafeden 4 füzesini boşaltıp `ilk_pitbull_odulu (+0.02 × 4)` topluyor; bu menzilden kaçan hedefe vuruş şansı `%0`.
  - Ardından `180°` soğuk dönüp `0.50` gazda **`Mach 1.43`** yapay süper-seyir hızıyla maç sonuna (`900 s`) kadar kaçıyor (`503k selfplay_mirror` kaydında ayrıklık **`365.2 NM`**'ye, `bc_init`'te `213 NM`'ye çıkıyor).

### 1.2. `365 NM` Sonsuz Kaçışın 4 Teknik Mekanizması
1. **`ATA = 180°` Simetri Kilidi + Donmuş Dead-Reckoning Hayaleti:** Hedef radardan çıkıp `30 s` sonra dead-reckoning donduğunda, ajan tam arkasına (`ATA = 180°`, `sin(180°) = 0`) kilitleniyor; mesafe büyüdükçe `est_menzil = R / 50 NM` girdisi eğitim dağılımı dışına (`7.3+` OOD) fırlıyor ve ağ `%100` olasılıkla `düz + askeri` seçiyor.
2. **Yapay `Mach 1.43` Hız Farkı:** JSBSim F-16 modelinde `0.50` gaz uçağı art yakıcısız `Mach 1.43`'e çıkarırken, C++ takipçisi `0.45` gazda `Mach 1.078` sürükleme duvarında kalıyor; kaçan ajana fiziksel olarak yetişilemiyor.
3. **Sınırsız Hava Sahası (`R_arena = ∞`):** Geri dönmeyi zorlayan hiçbir saha veya görev sınırı yok.
4. **Ödül Yapısı ve PBRS Tutarsızlığı:**
   - `ilk_pitbull_odulu (+0.02)` vuramayacak uzak atışları ödüllendiriyor (`atış sayısı 2.75 → 3.83`).
   - `vuramama_beraberlik (-0.40)` vurulmaya (`-1.10`) kıyasla çok konforlu; risk alıp ölmektense kaçıp berabere kalmak beklenen değeri maksimize ediyor.
   - Süre dolduğunda (`truncation`) enerji potansiyeli `Φ_after` sıfırlanmadığı için yüksek hızda (`Mach 1.43`) bitirmek ekstra pozitif PBRS getirisi bırakıyor.

### 1.3. Eğitim ve Ölçüm Altyapısında Yakalanan İkincil Hatalar
- **`eval.py` ödül uyumsuzluğu:** Sınav karnesi `config.yaml`'daki `config.odul` yerine sabit `V5RewardConfig()` kullanıyordu (eğitim, karne ve self-play kapısı farklı ölçekte ölçüm yapıyordu).
- **PPO ilk güncelleme sıçraması:** İlk PPO güncellemelerinde `approx_kl` `0.06–0.38` bandına fırlıyor (`normali ~0.02`), `target_kl` erken durdurması olmadığı için BC ağırlıkları hızla aşınıyor.
- **Bozuk `BC_fark` metriği:** `xray.py` içindeki mini sınav `BC_fark` hesabı GRU modellerinde her zaman `0` dönüyordu.

---

## 2. Fizik Denetimi ve Canlı Taktik Deneyler (`bvr-sim` vs Literatür / DCS)

### 2.1. Uçak ve Füze Fiziği Denetimi
1. **F-16 10 km İtki Tavanı (`0.45` Kararı):**
   - `0.45` gaz → **`Mach 1.078`** (gerçek F-16C Block 50 art yakıcısız askeri güç tavanıyla birebir uyumlu).
   - `0.50` gaz → **`Mach 1.394–1.43`** (gerçek dışı kuru süper-seyir).
   - **Karar:** Hem Mavi hem Kırmızı tarafta azami gaz **`0.45`** ile sınırlandırılacak.
2. **AIM-120C-5 (`aim120c5.yaml`) Sürükleme ve G Sınırı Denetimi:**
   - *Tyrell, Funk & Marton (2014) CFD Analizi* ile birebir koşulda (`10 km`, `M0.83` düz atış): bizim füze `7.75 s` yanma sonunda `Mach 4.05` tepe hıza ulaşıyor ve `120 s`'de `59.6 km` (`32.2 NM`) gidiyor; Tyrell CFD referansı `~66 km` (`35.6 NM`).
   - **Sonuç:** Füzemiz "aşırı güçlü" değil, aksine `%10` muhafazakâr. **`drag_coeff_base: 0.3` kesinlikle artırılmamalı.**
   - **Hız-Bağımlı Kaldırma G Sınırı (`lift_g_per_kpa: 0.30`):** Tyrell Şekil 26 (`30°` hücum açısı ayrılma sınırı: `700 m/s`'de `30g`, `300 m/s / M1.0`'da `~5.6g`) ile birebir örtüşür. `bvr-sim` içine eklendi; aktif edildiğinde yavaşlamış uçuş-sonu füzelerinin aşırı keskin dönüşünü fiziksel olarak kısıtlar.
3. **2D Doppler Notch ve 5. Nesil Sensörler:**
   - **2D Notch:** Eş-irtifa (`10 km`) uçuşta zemin yansıması (*ground clutter*) olmadığı için 2D'de yapay notch eklenmeyecek; **3D aşamasına** bırakıldı.
   - **5. Nesil Sensörler (`AESA 62.2 NM ±60°` + `RWR 110 NM` + `IR-MAWS 30 NM / 7.75 s` + `Pitbull RWR 10 NM`):** F-16 aşaması Kızılelma'nın doğrudan sensör ve algoritma test yatağı olduğu için **aynen açık tutulacak**.

### 2.2. Ampirik Vuruş ve Taktik Deneyleri (`0.45` Gazda Ölçüldü)
- **Kaçan Hedefe Gerçek Öldürme Menzili (NEZ):** Atış anında `180° OUT` dönen hedefe karşı **`≤ 18 NM` kesin isabet**, **`20 NM`'de `0.6 km` ıska** (`0.50` gazdaki `1.9 km` ıskadan daha iyi).
- **Savunma Manevraları Karşılaştırması:**
  - Sabit `55° Crank`: `30 NM` atışından kurtulur.
  - `90° Beam`: `26 NM` atışından kurtulur.
  - `S-Turn (±55° / ±80°)`: Hız ve kapanma geometrisi yüzünden `40 NM`'de bile vurulur (etkisiz).
- **Python Füze Uyarı Gecikmesi (`0 / 5 / 10 / 15 s`) Deneyi:** `20–24 NM` bandında **sıfır fark** yarattı (`0.6 km / 3.9 km / 7.3 km` ıska birebir aynı), çünkü C++ pilotları füzeyi görmese bile salt uçaklar arası mesafe `R ≤ MAR (~24 NM)` olduğu an `180° OUT` dönüyor.
- **5 Gerçek DCS Saldırı Taktiği × 6 C++ Pilotu (`50 NM` Kafa Kafaya):**
  - `double_tap_28_24`: En iyi sonuç **`2/6` galibiyet** (`banzai`, `tuzak_kacan`), `0` yenilgi, `4` beraberlik.
  - `press_22_18` ve `press_19_single`: **`0/6` galibiyet, `6/6` beraberlik** — tanrı-görüşlü (`truth=all`) `standart_skate` `24 NM`'de döndüğü için sonsuz sahada mesafe hiçbir zaman **`20.8 NM`** altına indirilemedi.

---

## 3. Oyun-Teorik Gerçeklik Kontrolü ve Yeni IOSM Tasarım İlkeleri

### 3.1. Neden Saha Sınırı (`R_arena`) `v6.1`'de Zorunludur?
1. **Tek Taraflı Kinematik Veto ($\Delta V_{\max} = 0$):** İki uçak da `M1.078` tavanındayken, B uçağı `23–24 NM`'de `180°` soğuk döndüğünde `~30 s`'lik `4G` dönüş sonunda mesafe en fazla `20.5–20.8 NM`'ye iner. B artık soğuk (`M1.08`) uzaklaşırken kuyruk-takibi (*stern-chase*) vuruş menzili `~12–14 NM`'ye düşer (`20.8 NM >> 13 NM`).
2. **`R_MAWS (30 NM) > MAR (24 NM) > NEZ (18.5 NM)`:** Öldürücü menzilden atılan her füze motor yanarken (`0–7.75 s`) savunmacı tarafından anında görülür.
3. **Kuyruk Takibinden Geri Dönüş Tuzağı (*Stern-Chase Recommit Trap*):** Soğuk kaçan uçak `21 NM` öndeyken tekrar savaşmak için `180°` dönmeye kalkarsa, arkadaki sıcak takipçi `30 s` dönüş süresinde `5+ NM` kapatıp mesafeyi `~15.5 NM` NEZ içine indirir ve dönen uçak daha radarını (`±60°`) oturtamadan vurulur. Bu nedenle **sonsuz sahada bir kez soğuk dönen ajanın matematiksel olarak tek rasyonel hamlesi maç bitene kadar kaçmaktır**.
4. **Sonuç:** Sadece yeni IOSM yapmak sonsuz sahada yetmez (RL-IOSM ve Self-Play kaçış dengesini yeniden keşfeder); sadece saha sınırı koyup tanrı-görüşlü C++ / BC-IOSM kullanmak da yetmez (C++ sensör kör noktalarını yaşamadığı için ajan bilgi harbi yerine sabit `24 NM` C++ MAR eğrisini ezberler). **Saha sınırı ve yeni sensör-yerel IOSM ekosistemi `v6.1`'de birlikte uygulanmalıdır.**

### 3.2. Mevcut IOSM'lerin ve `standart_skate` BC Başlangıcının İptal Sebebi
- Mevcut 18 IOSM (`6 C++ × ep3/10/25`), tanrı-görüşlü C++ yörüngelerinin saf BC kopyası olduğu için `30 NM at / 24 NM kaç` beraberlik kilidini miras aldı; `ep3` gerçekçi taktik hata değil yalnızca rastgele BC titremesi üretiyor.
- **5. Nesil Sensörlü BVR'de Öldürücülüğü Doğuran 2 Gerçek Kör Nokta:**
  1. *Sessiz Süzülme Boşluğu:* `t = 7.75 s` IR-MAWS sönüşünden `10 NM` pitbull RWR uyarısına kadar savunmacı füzenin menzilini/enerjisini göremez; soğuk kalma süresini tahmin etmek zorundadır.
  2. *Radar Gimbal Kopuşu (`|ATA| > 60°`):* Soğuk dönen pilotun AESA izi kopar; rakibin de soğuk mu döndüğünü yoksa arkasından tam gaz sıcak mı bastığını bilemez.
- **`standart_skate` BC (`bc_init.zip`) Tuzağı:** `standart_skate` `24 NM`'de `%95` olasılıkla kaçtığı için `24 → 18 NM` NEZ'e girmek üst üste `9` karar adımı boyunca BC politikasına ters gitmeyi gerektirir: $(0.05)^9 \approx 2 \times 10^{-12}$. Bu yüzden eski `bc_init.zip` **kullanılmayacak**; yerine yeni sensör-yerel pilotların `< 21 NM` kazanan maçlarından **yumuşatılmış BC (`label_smoothing = 0.15`)** üretilecek.

### 3.3. Standart PFSP'deki Gizli BVR Tuzağı ve `Threat-PFSP` Çözümü
- Standart PFSP (`w ∝ (1 - P(Kill))^p`) formülünde `%0 Kill / %100 Draw / %0 Loss` yapan pasif bir "kaplumbağa" model `1 - 0 = 1.0` ile **en yüksek ağırlığı** alır; üstelik beraberlik maçları tam süre (`270` adım) sürdüğü için PPO rollout tamponunun **`%75–85`'ini kaplumbağa maçları işgal eder**.
- **Çözüm:** Pasif snapshot'ları havuza hiç sokmayan **Kararlılık Kapısı (*Anti-Turtle Gate*)** + Maviyi gerçekten vuran rakiplere öncelik veren **`Threat-PFSP`**.

---

## 4. Tamamlanmış ve Doğrulanmış Değişiklikler (Hazır Durumda)

Aşağıdaki geliştirmeler çalışma alanında tamamlandı ve mevcut birim testlerinden (`68 passed` + `80 passed`) geçti:
1. **BVR-Viewer ve GRU Karar Röntgeni (`insight.py`, `model_controller.py`, `eval.py`, `controller.py`, `BVR-Viewer/*`):**
   - GRU modelleri için gerçek `|grad × obs|` girdi önem yüzdeleri (`Manevra`, `İtki`, `Ateş` temiz Türkçe etiketleriyle).
   - İzole `_truth_picture` üzerinden sıfır aktör sızıntısıyla (bit-for-bit aynı uçuş/atış kanıtlı) canlı **Asimetrik Kritik `V(s)` beklenti** grafiği ve adım/toplam ödül telemetrisi.
   - Mavi uçağın gerçekçi AESA radar konisi (`±60° · 62.24 NM`) çizimi (eski `v6.0` kayıtları için otomatik yedekli).
   - 2D ve 3D sahnede düşman uçağın adının hemen yanında **radar görünürlük noktası** (radarda görülüyorsa **yeşil ●**, görünmüyorsa **gri ●**).
2. **`bvr-sim` Hız-Bağımlı Füze G Sınırı (`missile.py`, `aim120c5.yaml`):**
   - `max_g_from_lift(density, speed, lift_g_per_kpa)` fonksiyonu ve birim testleri eklendi (`lift_g_per_kpa` profil ayarıyla açılmaya hazır).

---

## 5. Yapılması Gereken Her Şey — Adım Adım Uygulama Planı (`ajan_v6.1`)

### Faz 0 — Mevcut Temiz Değişikliklerin Commit'i ve Fizik Sabitlemesi
- [ ] **0.1. Temiz Commit:** Şu an çalışma alanında hazır olan BVR-Viewer + GRU telemetri ve `bvr-sim` `lift_g_per_kpa` altyapısını ayrı, temiz bir commit olarak kaydet.
- [ ] **0.2. İki Taraflı `0.45` Gaz Sınırı:**
  - `projects/bvr-rl/otopilot_agent/env/actions.py`: `THROTTLE_CHOICES` içindeki `"askeri"` kademesini `0.50` (`THROTTLE_MRT`) yerine **`0.45`** (`Mach 1.078`) yap (veya `config.ortam.azami_gaz` ile bağla; varsayılan `v6.1` için `0.45`).
  - `projects/otopilot_cpp_multi_pilot` 2D stres testi tarafında da C++ savunma/kovalama tavanının `0.45` olduğundan emin ol.
- [ ] **0.3. Füze Kaldırma G Sınırı Aktifleştirmesi:**
  - `aim120c5.yaml` (veya `v6.1` senaryo füze profili) üzerinde `lift_g_per_kpa: 0.30` ayarını aktif et (`test_missile.py` içindeki varsayılan değer testini buna uygun güncelle).

---

### Faz 1 — Saha Sınırı (`R_arena = 60–65 NM`), `540 s` Ufuk ve `103` Girdili Sensör Gözlemi
*(Varsayılan `saha_yaricapi_nm: 0.0` tutularak `v5` ve `v6.0` testleriyle `%100` geriye dönük uyumluluk korunur.)*

- [ ] **1.1. Yapılandırma (`env/config.py`):**
  - `EnvSettings` içine `saha_yaricapi_nm: float = 0.0` ve `saha_ihlal_tolerans_sn: float = 10.0` ekle.
  - `v6.1/config.yaml` için `saha_yaricapi_nm: 65.0` *(Faz 2 turnuvasında `55–65 NM` kalibre edilecek)* ve `azami_ucus_suresi_sn: 540.0` (`270` karar adımı) ayarla.
- [ ] **1.2. Saha Merkezi ve Geometri (`env/scenarios.py`):**
  - `build_scenario()` içine saha merkezini (`bullseye_lat`, `bullseye_lon` = Mavi ve Kırmızı başlangıç noktalarının tam ortası) `sc["world"]["arena"]` sözlüğü olarak yaz (`50–60 NM` başlangıçta her iki uçak merkezden `25–30 NM` uzakta doğar, arkalarında `35–40 NM` pump/drag alanı kalır).
  - Uçağın merkeze yatay mesafesini (`d_center_nm`) ve merkez kerterizini (`bearing_to_center_deg`) hesaplayan yardımcı fonksiyonu ekle.
- [ ] **1.3. Gözlem Uzayı Güncellemesi (`env/observation_sensor.py` ve `training/policy_gru.py`):**
  - `saha_yaricapi_nm > 0` olduğunda aktör gözlemine **3 bullseye/saha özelliği** ekle (`100 → 103` float; Asimetrik Kritik `134 → 137` float):
    1. `saha_marji = clip((R_arena - d_center_nm) / R_arena, -0.5, 1.0)` (`1.0` merkezde, `0.0` sınırda, `<0` sınır dışı)
    2. `merkez_ata_sin = sin(bearing_to_center - own_heading)`
    3. `merkez_ata_cos = cos(bearing_to_center - own_heading)`
  - Dead-reckoning `est_menzil / 50.0` girdisini `2.5` (`125 NM`) ile kırp (OOD koruması).
  - `SensorAttentionExtractor` ve `TruthAttentionExtractor` indekslerini `own_size` (`15` veya `18`) dinamik olacak şekilde güncelle.
- [ ] **1.4. Anti-Reward-Hacking Saha İhlali Bitiş Kuralı (`env/combat_env.py` ve `eval/eval.py`):**
  - **Mavi** saha dışına çıkarsa (`d_blue > R_arena`, `>10 s` veya anlık sınır): bölüm biter, Mavi **yenilmiş (`outcome = "loss"`, `-1.00`)** sayılır.
  - **Kırmızı** saha dışına çıkarsa (`d_red > R_arena`): bölüm **`outcome = "draw"` (`-0.65`)** olarak biter — Maviye rakip hatasından **asla `+1.00` bedava puan verilmez** (sumo gibi dışarı itme hilesi tamamen kapalı).

---

### Faz 2 — Katman-1: 5 Sensör-Yerel Parametrik Pilot (`SensorTacticalPilot`) ve `< 2 Dk` Yanlışlama Testi
*(Tanrı-görüşlü C++ filtrelenmez; sıfır hileyle doğrudan `Picture` sensör verisi ve RL'in birebir aynı ayrık aksiyon uzayı `[9 dönüş × 3 itki × 2 ateş, 2.0 s, 2-adım ateş onayı, 0.45 gaz]` üzerinde çalışır.)*

- [ ] **2.1. İki Sensör İnanç Modülü (`otopilot_agent/pilots/sensor_tactical.py`):**
  - **`ThreatClock`:** `IR-MAWS` uyarısı geldiği an o anki tahmini menzilden ($\hat{R}_{\text{launch}}$) bir tehdit süzülme sayacı ($\hat{T}_{\text{coast}} \approx 25\text{--}45\text{ s}$) başlatır; `7.75 s` sonra roket motoru sönüp uyarı kaybolsa bile sayacı sıfırlamaz. `10 NM` pitbull RWR uyarısı gelirse acil savunmaya geçer.
  - **`TrackBelief`:** `|ATA| > 60°` olup radar izi koptuğunda geçen süreye göre rakibin sıcak basma ihtimalini hesaba katar; `saha_marji` daraldığında saha dışına taşmadan merkeze doğru yay çizerek (*slice-back*) geri döner.
- [ ] **2.2. Boyutsuz Oranlarla 5 Taktik Arketip + Sert Savunma Tabanı:**
  - Tüm menzil eşikleri sabit F-16 sayıları yerine profilin `NEZ_profile` ve `R_radar_profile` oranlarıyla tanımlanır (**Kızılelma'ya 0 dakikada taşınabilirlik**).
  - **Sert Savunma Tabanı:** Hiçbir arketip `> 26 NM` füze uyarısına karşı `banzai` gibi düz uçmaz (en az `50–55° Crank` veya `90° Beam` yapar).
  - **Bölüm Başı Jitter:** Eğitim sırasında her reset'te eşik parametreleri `±%15` rastgele çekilir (sabit menzil ezberi önlenir).
  - **5 Arketip Kadrosu:**
    1. `sn_skate_disciplined`: `~30 NM` ilk atış → `55°` crank → `25 s` soğuk pump → saha kenarında yay çizerek recommit.
    2. `sn_double_tap_press`: `~30 NM` baskı atışı → `50°` crank ile yaklaşma → `20–22 NM` ikinci atış → kısa `15 s` pump.
    3. `sn_silent_ambush`: `30 NM`'de **ateş etmez** (erken IR-MAWS uyarısı vermez!), `45°` ofsetle süzülüp ilk füzeyi `19–21 NM` NEZ sınırında atar ve sert `4G` savunmaya kırılır.
    4. `sn_feint_recommit`: `~32 NM` yoklama atışı → `12 s` kısa sahte soğuk dönüş → kovalayan rakibin yüzüne `4G` ani dönüş.
    5. `sn_attrition_defender`: Mühimmat saklar, gelen ilk 2 füzeyi crank/beam/kısa drag ile savuşturur, rakip mühimmatı azaldığında `< 18 NM` tam baskıya girer.
  - **Test Probu (Eğitime Girmez):** `spam_38nm_skate` (`35–40 NM`'de 4 füzesini boşaltıp kaçan hile testi pilotu).
- [ ] **2.3. Zorunlu `< 2 Dakikalık` Yanlışlama Turnuvası (`200` Maç — RL'den Önce Geçiş Kapısı!):**
  - `5 × 5 × 8 seed = 200` maç + `spam_38nm_skate` prob maçlarını paralel koşturacak betiği (`eval/verify_sensor_arena.py`) yaz ve çalıştır.
  - **3 Zorunlu Kapı (Bu 3 kapı geçmeden BC/RL başlatılmaz):**
    1. **Öldürücülük Kapısı:** `5×5` matriste `Beraberlik ≤ %35`, temiz `Kill ≥ %40`, `Trade ≤ %20`.
    2. **Anti-Spam Kapısı:** `spam_38nm_skate` probunun 5 arketipe karşı `Kill` oranı **`≤ %5`**.
    3. **Skate Kırılabilirliği Kapısı:** `sn_skate_disciplined`'a karşı saldırgan/yıpratıcı arketiplerden en az biri **`≥ %35` temiz `Kill`** almalı *(eğer `65 NM`'de düşük kalırsa `R_arena` `55–60 NM` bandına çekilip 90 saniyede yeniden doğrulanır)*.

---

### Faz 3 — Temiz Terminal Ödül, PPO Kararlılığı ve Yeni Karne Metrikleri

- [ ] **3.1. Ödül Sistemi Güncellemesi (`env/reward.py`, `env/combat_env.py`, `eval/eval.py`):**
  - Terminal sonuç merdiveni (`v6.1/config.yaml`):
    - `dusmani_dusurme: +1.00`
    - `kalan_fuze_tasarrufu: +0.04` *(yalnızca `dusmani_dusurme` durumunda aktif)*
    - `vuramama_beraberlik: -0.65`
    - `takas: -0.80` *(beraberlikten kötü, vurulmadan iyi: `+1.00 > -0.65 > -0.80 > -1.00`)*
    - `vurulma_veya_cakilma: -1.00` *(Mavi saha dışı ihlali de `-1.00`)*
    - `ilk_pitbull_odulu: 0.00` *(kapatıldı)*
    - `bos_adim_cezasi: -0.0004`
    - `ozgul_enerji_pbrs_agirligi: 0.02`
    - `dusuk_enerji_cezasi: -0.004`, `sol_sag_zikzak_cezasi: -0.001`
  - **PBRS Bitiş Düzeltmesi:** Bölüm nasıl biterse bitsin (`win / loss / trade / draw / timeout / winchester / arena`) son adımda **`Φ_after = 0.0`** sıfırlansın (yüksek hızda beraberlik bitirme sızıntısı kapanır).
  - **Winchester Peşin Zaman Cezası:** İki tarafın füzesi erken bittiğinde (`winchester`), `540 s`'ye kadar kalan adımların `remaining_steps × bos_adim_cezasi` tutarı son adımda peşin düşülsün (erken füze boşaltıp zaman cezasından kaçma hilesi kapanır).
  - **`eval.py` Ödül Eşitlemesi:** `eval.py` sabit `V5RewardConfig()` yerine `config.odul` okusun.
- [ ] **3.2. PPO Kararlılığı ve Röntgen Düzeltmesi (`training/recurrent_ppo.py`, `eval/xray.py`):**
  - `RecurrentKLAsymmetricPPO` içine `target_kl: float = 0.02` (`config.yaml`: `hedef_kl: 0.02`) erken epoch durdurma ekle (`approx_kl > 1.5 × target_kl` olunca o güncellemenin kalan epoch'larını kes).
  - `xray.py` içindeki `BC_fark` hesabını GRU modelleri için gerçek gizli durum (`hidden state`) sekansıyla çalışacak şekilde düzelt.
- [ ] **3.3. Yeni Taktik Karne Metrikleri (`eval/eval.py`, `report/sections.py`):**
  - Her sınav karnesine şu doğrudan teşhis sütunlarını ekle:
    - `ort_atis_nm` (ortalama atış menzili), `<20nm_atis_%` (NEZ içi atış payı), `>35nm_atis` (maç başı çöp atış)
    - `min_mesafe_nm` (maç içi en yakın mesafe)
    - `hot_% / crank_% / cold_%` (`|ATA| < 35°`, `35–70°`, `> 110°` uçuş süresi dağılımı)
    - `radar_iz_%` (hedefi aktif radarda tutma oranı) ve `dl_koruma_%` (atıştan pitbull'a datalink koruma oranı)
    - `saha_ihlali_%` (Mavi/Kırmızı saha dışına çıkma oranı)

---

### Faz 4 — Yumuşak Sensör-Yerel BC (`bc_sn_init.zip`) ve Katman-2 Nöral RL IOSM Üretimi

- [ ] **4.1. Filtrelenmiş Sensör-Yerel BC Veri Toplama (`eval/collect_bc.py`):**
  - Katman-1'deki saldırgan/dengeli `SensorTacticalPilot` arketiplerinin diğer Katman-1 rakiplerine karşı oynadığı maçlardan **yalnızca `< 22 NM`'ye girip temiz `Kill` aldığı başarılı yörüngeleri** filtreleyerek `.npz` toplayan `--sensor-native-filtered` modunu ekle (`~1500` kazanan uçuş, 12 işçiyle `~5–8 dk`).
- [ ] **4.2. Etiket Yumuşatmalı (`label_smoothing = 0.15`) Ortak GRU-BC Eğitimi (`training/train_bc.py`):**
  - `_loss_from_logits()` fonksiyonuna `label_smoothing: float = 0.15` desteği ekle (başlangıç entropisini korur, `%99.9` aşırı emin logit kilitlenmesini önler).
  - Ortak başlangıç modeli `ajanlar/ajan_v6/v6.1/models/bc_sn_init.zip` dosyasını üret (`~15–20 dk`).
- [ ] **4.3. Katman-2: 6 Adet Risk-Çeşitli Nöral `GRU(128)` IOSM + 1 Held-Out Sınav IOSM Üretimi:**
  - Ara adım ödül hilesi olmadan, `bc_sn_init.zip` üzerinden **yalnızca terminal ödül matrisi farklı** 3 ayrı karakterde `300k` adımlık (`150k` ve `300k` checkpoint'leri kaydedilerek = **6 Nöral IOSM**, toplam tek seferlik `~2.5 saat`) PPO eğitimi için tek komutluk otomasyon betiği (`training/build_neural_iosms.py`) hazırla:
    1. `iosm_brawler_{150k,300k}.zip`: `Kill +1.00, Trade -0.25, Loss -0.65, Draw -1.00` *(beraberlikten nefret eden yakın NEZ avcısı)*
    2. `iosm_sniper_{150k,300k}.zip`: `Kill +1.00 + 0.12×kalan_füze, Draw -0.50, Trade -0.85, Loss -1.00` *(mühimmat saklayan keskin nişancı)*
    3. `iosm_counter_{150k,300k}.zip`: `Kill +1.00, Draw -0.80, Trade -0.80, Loss -1.00` *(dengeli karşı-atakçı)*
  - **Sınav İçin Ayrılmış Bağımsız Model (`Karne-1`):** Eğitim havuzuna **hiç girmeyecek** farklı tohumlu 1 adet `iosm_holdout_exam.zip` (`300k` adım) üret (`ajanlar/ajan_v6/v6.1/models/exam_holdout/`).

---

### Faz 5 — Ana `ajan_v6.1` Eğitimi (`Threat-PFSP` + Kararlılık Kapılı Self-Play)

- [ ] **5.1. Rakip Havuzu ve `Threat-PFSP` (`env/combat_env.py`, `training/callbacks.py`):**
  - Tanrı-görüşlü C++ pilotlarını eğitimden tamamen çıkar (`gercek_cpp_orani: 0.0`).
  - **Aşamalı Rakip Karışımı:**
    - İlk `200k` adım: `%60` Jitter'lı Katman-1 (`5 SensorTacticalPilot`) + `%40` Katman-2 (`6 Nöral RL IOSM`).
    - `200k → 1.2M` adım: **`%30` Katman-1 + `%35` Katman-2 + `%35` Katman-3 Self-Play** (maksimum `8` anlık görüntü).
  - **`Threat-PFSP` Örnekleme Formülü:**
    $$w_i \propto \Big(2.0 \cdot P(\text{Loss}_i) + 1.2 \cdot P(\text{Trade}_i) + 0.6 \cdot P(\text{Draw}_i)\mathbb{I}[P(\text{Kill}_i) < 0.5] + P(\text{Kill}_i)(1 - P(\text{Kill}_i))\Big)^{1.5}$$
  - **Self-Play Kararlılık Kapısı (*Anti-Turtle Gate*):** Aday snapshot'ın havuza kabul edilmesi için sınavda **`Kill + Loss + Trade ≥ %40`**, **`Kill ≥ %15`** ve **`ort_atis ≥ 1.2`** şartlarını birlikte sağlaması zorunlu olsun (kaçak/pasif modeller havuza giremez).
- [ ] **5.2. `ajanlar/ajan_v6/v6.1/config.yaml` ve `ingredients.md` Kurulumu:**
  - Başlangıç modeli: `bc_sn_init.zip`.
  - Kritik ön ısıtma: `50_000` adım (Aktör+GRU donuk).
  - KL çapası: Çok hafif ve kısa (`kl_capasi_baslangic: 0.02`, `kl_capasi_taban: 0.00`, `kl_sonumleme_adimi: 100_000` — BC'ye çivilenmeyi önler) + `hedef_kl: 0.02`.
  - Toplam PPO adımı: `1_000_000 – 1_200_000` adım (`~3.5 saat`).

---

### Faz 6 — 3 Katmanlı Değerlendirme Karnesi (`eval/eval.py`)

Her ana checkpoint `3` ayrı sınav bataryasıyla raporlanacak:
1. **Karne 1 — Birincil Operasyonel Sınav (Adil, Eğitimde Hiç Görülmemiş Sensörlü Rakipler):**
   - Eğitim dışı tutulmuş `3` yeni `SensorTacticalPilot` profili + bağımsız `iosm_holdout_exam.zip` (`10` sensör geometrisi × `4` rakip = `40` maç).
   - **`v6.1` Başarı Hedefi:** `Kill ≥ %50`, `Loss ≤ %18`, `Trade ≤ %15`, `Draw ≤ %25`, `>35 NM atış ≤ 0.3/maç`.
2. **Karne 2 — İstismar Edilebilirlik Testi (*Post-Hoc Exploiter*):**
   - Eğitimi biten donmuş `ajan_v6.1`'e karşı *yalnızca onu yenmek için* `250k` adımlık (`~45 dk`) bir RL Exploiter eğitilir. Exploiter'ın `Kill` oranı `%25–30` altında kalıyorsa modelde sömürülebilir kör nokta yoktur.
3. **Karne 3 — Tanrı-Görüşlü C++ Stres Testi (`65 NM` Sahada 6 C++ Pilotu, `60` Maç):**
   - Yalnızca üst-sınır hayatta kalma ve saha sıkıştırma sınavı olarak koşulur (**Hedef:** her şeyi gören C++'a karşı `Loss ≤ %10`).

---

### Faz 7 — Sonraki Yol Haritası (`v6.2` → `Kızılelma` → `3D` ve Teknik Borç)

1. **`ajan_v6.2` (Görev Asimetrisi ve EMCON):**
   - Simetrik daire yerine gerçekçi **DCA CAP Savunmacısı vs OCA Hava Sahası Delicisi** görev geometrisi.
   - Karne-2'deki Post-Hoc Exploiter modelinin kalıcı olarak IOSM havuzuna eklenmesi.
   - Opsiyonel 4. aksiyon kafası olarak **Radar EMCON (AESA Aç/Kapat)** (`110 NM` RWR yayınını kesip pasif `30 NM IR-MAWS` ile sessiz pusu kurma).
2. **`Kızılelma` Geçişi (`ucak_profili: kizilelma`):**
   - Düşük RCS nedeniyle AESA tespit menzili `62 NM → ~22–30 NM` bandına inerken `30 NM IR-MAWS` birincil erken uyarı sensörü haline gelecek; sesaltı/transonik hız zarfı `NEZ` ve dönüş yarıçaplarını değiştirecek.
   - Boyutsuz oranlarla yazılan `SensorTacticalPilot` Kızılelma profiliyle doğrudan çalışır:
     1. `< 2 dk` Kızılelma `5×5` yanlışlama turnuvası ve saha yarıçapı kalibrasyonu,
     2. Filtrelenmiş Kızılelma BC + 6 Kızılelma Nöral RL IOSM üretimi (`~2.5 saat`),
     3. `ajan_kizilelma` ana PPO eğitimi (`~3.5 saat`).
3. **`3D` BVR Geçişi:**
   - İrtifa/yunuslama kontrol kafası (art yakıcısız enerji-irtifa takası, loft ve dalışla füze enerjisi kırma).
   - `asagi_bakis_notch_esigi_m: 300.0` ile gerçek **look-down Doppler notch** devreye girer; `lift_g_per_kpa: 0.30` yüksek irtifada füze manevra sınırını gerçekçi belirler.
   - 3D `SensorTacticalPilot` + 3D Nöral RL IOSM havuzu üretimi.
4. **Kod Tabanı Sadeleştirmesi (`ajanlar/YAPILACAKLAR.md`):**
   - `v5` ön ekli sınıf/dosya adlarının (`V5CombatEnv`, `V5ModelController`, `V5RewardConfig`) genel ve sade isimlere (`CombatEnv`, `ModelController`, `RewardConfig`) temizlenmesi ve `train_ppo.py` modülerleştirilmesi.
