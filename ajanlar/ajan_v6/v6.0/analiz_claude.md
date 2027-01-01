# ajan_v6.0 — 1M eğitim sonrası analiz

> **Kapsam:** eğitim günlüğü (172 satır), konsol, 5 karne (BC, 251k, 503k, 755k, 1M), IOSM Elo kontrolü, 4 grup uçuş kaydı
> (BC, 251k/503k, 1M ve C++ turnuvası: toplam 860 füze tek tek), ödül ve PPO kodu, füze/motor modeli, 20 makalenin ilgili bölümleri
> ve yeni bir ölçüm (savunan C++'a karşı öldürme menzili).
> **Tarih:** 2027-01-01

---

## 0. Tek cümlelik teşhis

**Oyun, beraberliğe kilitli bir oyun. Ajan da bunu doğru öğrendi:** 4 füzeyi ilk 90 saniyede vuramayacağı menzilden (38 → 26 NM) atıp
pitbull bonusunu topluyor. Sonra kalan ~13 dakika boyunca askeri güçte, Mach 1.3-1.4'te düz kaçıyor. C++ onu `COMMIT` gazında (0.45,
Mach 1.08) kovaladığı için hiçbir zaman yetişemiyor. Sensörler, GRU ve asimetrik kritik sorunun kaynağı değil.

---

## 1. Kanıtlar

### 1.1 Oyunun kendisi beraberlik üretiyor (ajan yokken bile)

| Karşılaşma | Maç | Galibiyet | Beraberlik |
|---|---:|---:|---:|
| C++ ↔ C++ turnuvası (`turnuva_2d_10000m_4geo`) | 120 | 10 (hepsi `banzai`'li maçlarda) | **%92** |
| IOSM Elo kontrolü (`cpp:standart_skate`) | 40 | 4 | %90 |
| v5.2 (tam bilgi, sensörsüz) 1M karnesi | 60 | %15 | %82 |
| v6.0 BC karnesi | 60 | %18 | %82 |
| v6.0 1M karnesi | 60 | %5 | **%95** |

- Turnuvada atılan **561 füzeden 10'u** isabet etmiş (%1.8). 10 isabetin **10'u** da `banzai`'nin karıştığı maçlarda.
  `banzai` savunma yapmayan tek pilot. Kendini savunan hiçbir hedef vurulmamış.
- Kaybolan füzelerin %80-90'ı **Mach 0.6 sınırına düşerek** bitiyor (`min_guide_mach`), yani enerjisi tükeniyor.
- v5 (tam bilgi) ile v6 (sensörlü) aynı tabloyu veriyor. **Sensör kısıtı beraberliğin sebebi değil.**

### 1.2 Vurmak mümkün, ama yalnızca 18 NM'nin içinden (yeni ölçüm)

Mavi t = 0.5 s'de tek füze atıyor ve burnu hedefte destekliyor. Kırmızı gerçek C++ ön ayarı (2D, tam bilgi); füzeyi görür görmez 180° dönüp kaçıyor:

| Menzil (NM) | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|
| 6 C++ ön ayarının **hepsi** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |

Sınır keskin: **~18-20 NM.** Eğitim ve sınav kayıtlarında ise:

| Kaynak | Atış menzili (medyan) | En kısa atış | 20 NM içinden atış |
|---|---:|---:|---:|
| C++ turnuvası (561 füze) | 30.1 NM | 20.8 | 0 |
| v6 BC (33 füze) | 29.6 NM | 25.1 | 0 |
| v6 251k + 503k (90 füze) | 28.6 NM | 17.8 | 2 |
| v6 1M (60 füze) | **32.8 NM** | 23.2 | 0 |

Hiçbir kayıtta iki uçak **20 NM'den yakına** gelmemiş (ortalama en yakın mesafe: BC 20.8, 251k 20.1, 503k 20.9, 1M 22.1 NM).
Öğretmen C++'ların hepsi ~30 NM'de atıp dönüyor; **öldürücü atışın nasıl yapılacağını gösteren tek bir öğretmen yok.**

### 1.3 Ajanın 1M'deki davranışı (14 uçuş, tek tek)

Standart düzen (`standart_skate_50nm_headon`, diğerleri de aynı):

| t (s) | Olay |
|---:|---|
| 36 / 48 / 60 / 78 | 4 füze atılıyor: **37.9 / 33.7 / 29.8 / 25.6 NM** (her fırsatta: 10 s bekleme + 2 adım onay = 12 s) |
| 80-112 | 4 füzenin hepsi pitbull → **+0.08 ödül** |
| 156-176 | 4 füze de enerjisi bitip kayboluyor (Mach 0.6) |
| 100 → 900 | Ajan sırtı dönük, askeri güç, **Mach 1.43**'e kadar hızlanıyor; mesafe 80 NM'ye açılıyor |

| Kontrol noktası | Atış | Son atış zamanı | Atış sonrası sırtı dönük | Mavi Mach | Kırmızı Mach |
|---|---:|---:|---:|---:|---:|
| BC | 2.75 | 399 s | %65 | 1.05 | 0.97 |
| 251k | 2.75 | 407 s | %57 | 1.12 | 1.02 |
| 503k | 2.83 | 209 s | %57 | 1.12 | 1.06 |
| **1M** | **3.83** | **128 s** | **%96** | **1.24** | 1.06 |

Self-play aynasında iki kopya birbirinden kaçarken mesafe 365 NM'ye çıkmış.

### 1.4 Neden kaçmak her zaman işe yarıyor: gaz 0.45 ↔ 0.50

- F-16 JSBSim modelinde `throttle-cmd 0.5 × 2 = 1.0` tam askeri güç; art yakıcı 1.0'ın üstünde başlıyor.
- C++ `COMMIT`'te **0.45** kullanıyor (kayıtta 760 örnekte sabit 0.45). %90 itkide ses altı sürükleme duvarını aşamıyor:
  **Mach 1.08**'de takılıyor.
- Ajan 0.50 ile duvarı aşıp **Mach 1.43**'e çıkıyor. Kovalayan C++ mesafeyi hiçbir zaman kapatamıyor.
- Mach 1.43'te kaçan hedefe karşı füzenin yetişebileceği menzil (`AIM120C_KILL_COLD`) yaklaşık 10 NM'ye iniyor.
- Not: F-16'nın art yakıcısız Mach 1.43 yapması gerçekçi değil (gerçekte yaklaşık Mach 1.1). Model bu hızda savunmayı
  aşırı güçlü yapıyor. Ayrıca bakılmalı.

### 1.5 Ödül, bu davranışı en iyi strateji yapıyor

Kaçma stratejisinin bölüm getirisi: beraberlik −0.40, zaman cezası ~−0.17, pitbull +0.08 → **≈ −0.5 ile −0.58**
(konsoldaki −0.58 ile birebir). Hiç riski yok.

Saldırmanın mantıklı olması için `P(vurma) × (1 + 0.40) > P(vurulma) × (1.10 − 0.40)`, yani **her vurulmaya en az 0.5 vurma** gerekiyor.
Savunan rakibe karşı vurma olasılığı ~%0 iken saldırmak her zaman zararlı.

Ödüldeki somut hatalar:

1. **`ilk_pitbull_odulu` (+0.02 × 4):** Isabet ihtimali sıfır olan uzun menzilli atışı ödüllendiriyor. Pitbull oranı %93-100, isabet %1.
   Atış sayısı 2.75'ten 3.83'e, atış menzili 29.6'dan 32.8 NM'ye çıktı. Bu bir ödül sömürüsü.
2. **Iska cezası yok, füze tasarrufu yalnız galibiyette:** Galibiyet hiç olmadığı için füze saklamanın değeri sıfır.
3. **Beraberlik (−0.40) vurulmaya (−1.10) göre çok hafif:** Literatürle karşılaştırma aşağıda (§3).
4. **PBRS tutarsızlığı:** Süre dolumunda `terminated=True` ama Φ sıfırlanmıyor. Beraberlikle biten bölüm son adımda
   ~+0.08 (yüksek hızda) alıyor; vurma ve vurulmada Φ sıfırlanıyor. "Beraberliğe hızlı bitir" yönünde küçük bir eğilim.
   Kaynağı: "Φ yalnız gerçek bitişte sıfırlanır" kuralı (zaman aşımı *kesme* sayılırken doğruydu) ile sonradan eklenen
   "600/900 s'de `terminated=True`" değişikliğinin birleşimi. İkisi birlikte tutarsız.

### 1.6 Optimizasyon (ikincil)

- PPO'nun ilk ~100k adımında `approx_kl` **0.06-0.38**, `clip_fraction` 0.12-0.22 (normali ~0.01-0.02 ve ~0.1).
  `target_kl` ile erken durdurma yok. Rollout başına 4 epoch × 24 mini-yığın = 96 Adam adımı atılıyor, mini-yığın da küçük (8 şerit).
  BC bilgisi ilk güncellemelerde hızla aşınıyor.
- BC'den uzaklaşma (KL) 500k'ya kadar 0.2'den **2.98**'e çıkmış, β o sırada neredeyse sıfır. β = 0 olunca KL hiç ölçülmüyor.
  Mini sınavdaki `KL_donus=0.000 BC_fark=%0.0` her zaman sıfır: **metrik çalışmıyor.**
- GRU gizli durumunun veri toplama ve eğitimde taşınması doğru. Kritik sağlıklı: açıklanan varyans 0.7-0.9, değer kaybı düşük.

### 1.7 Verimlilik

Bölüm ortalama 834 s sürüyor. Son füzeler ~250 s civarında bitiyor. **Simülasyon süresinin ~%70'i kimsenin
füze atamayacağı kaçma/kovalama evresine** gidiyor. Winchester erken bitişi iki tarafın da füzesinin bitmesini bekliyor,
C++ ise genelde 1-2 füze atıp kalanını saklıyor.

### 1.8 Değerlendirme

- 60 maçlık C++ sınavında rakiplerin 5'i zaten "yenilemez" (herkes onlara berabere kalıyor). Sınav ilerlemeyi ayırt edemiyor.
- 12 maçlık mini sınav çok gürültülü.
- Atış menzili, 20 NM içi atış oranı, en yakın mesafe ve atış sonrası kaçma oranı ölçülmüyor. Sorunu doğrudan gösterecek metrikler bunlar.

---

## 2. Doğru çalışanlar

- Sensör hattı, GRU ve asimetrik kritik teknik olarak çalışıyor. Ajan sensör kısıtına rağmen ölmüyor (1M'de %0 vurulma).
- Savunma becerisi var: 755k'da saldırıya döndüğünde %22 vuruldu, 1M'de bu risk ortadan kalktı.
- BC, öğretmeni yüksek doğrulukla kopyalıyor (manevra %94.6, ateş %98.6).

---

## 3. Literatürle karşılaştırma

| Çalışma | Beraberlik / süre dolumu | Vurulma | Iska | Diğer |
|---|---|---|---|---|
| **Guo 2026** (FSM rakip, öğretmenle başlatma) | **−10** | −10 | **−1.5** | pitbull +1 (ıska ile net −0.5); yaşama ödülü *negatif* ("kaçarak ödül biriktirmesin diye") |
| **Zhao 2024** (%79 galibiyet, 0 beraberlik) | — | −2000 | **−50** | saha dışı −1000; yaklaşma (kapanma hızı) ödülü |
| **Wang 2025** | beraberlik ayrı ölçülüyor; IL yönteminde %45 beraberlik "başarısızlık" olarak raporlanmış | −25 | kaçan füze **−6** | — |
| **v6.0** | **−0.40** | −1.10 | **yok** | pitbull **+0.02** (ıska cezası yok) |

Ortak ders: beraberlik ve boşa füze cezalandırılıyor, saha sınırlı. Bizde üçü de tersine.

---

## 4. Çözüm önerileri (öncelik sırasıyla)

### A. Ortam: kaçmayı imkânsız yap (en büyük kaldıraç)

1. **Saha sınırı:** örneğin başlangıç orta noktasından 70-80 NM. Dışına çıkmak vurulma sayılır (Zhao: saha dışı = çakılma).
   Sonsuz kaçış kapanır. Sürüklemeden sonra geri dönmek zorunlu olur.
2. **C++ kovalama gazı:** `COMMIT`/`CHASE`'te hedef sırtı dönükse 0.50. C++'taki `keep_chasing` / `chase_or_let_go` boş.
3. **Erken bitiş:** havada füze yoksa ve biri winchester olduysa bölüm bitsin. Simülasyon süresinin ~%70'i geri kazanılır.
4. **F-16 askeri güçte Mach 1.43:** JSBSim modeli doğrulanmalı (gerçek değer ~Mach 1.1). Kaçışı aşırı güçlü yapıyor.

### B. Ödül

1. `ilk_pitbull_odulu` **kaldırılsın**, yerine **ıska cezası** (−0.05 ile −0.10 / füze).
2. **Beraberlik ağırlaşsın:** öneri −0.80 (takas −0.90, vurulma −1.10; sıra vurma > beraberlik > takas > vurulma korunur).
   Saldırı eşiği "vurulma başına 0.5 vurma"dan "0.17 vurma"ya iner.
3. **PBRS:** süre dolumu `terminated=True` olduğu sürece Φ her bitişte sıfırlansın (ya da PBRS kaldırılsın).
4. (İsteğe bağlı) Zhao'daki gibi kapanma hızı ödülü. Saha sınırı ve beraberlik cezası yeterli olursa gerek kalmaz.

### C. Öğretmen (BC'nin verdiği şey)

1. **Öldürücü atış yapan bir öğretmen:** ilk atış baskı için TR'de (~30 NM), savunma, yeniden yaklaşma, **ikinci atış NEZ içinde
   (≤ 18 NM).** Ölçüm bunun altı C++'a da işlediğini gösteriyor.
2. **Kapı:** BC'den önce bu öğretmen turnuvada savunan C++'ları gerçekten yenmeli (ör. ≥ %30 galibiyet). Yenemiyorsa BC de yenemez.

### D. PPO

1. `target_kl ≈ 0.02` ile erken durdurma. İlk 100k'da `lr` düşük ya da epoch sayısı 2.
2. BC'ye KL her zaman ölçülsün (β = 0 iken de). Mini sınavdaki `BC_fark` düzeltilsin.

### E. Değerlendirme

Karneye eklenecek metrikler: atış menzili dağılımı, 20 NM içi atış %, en yakın mesafe, son atış zamanı, atış sonrası sırtı dönük %.
Kapı örneği: "1M'de 20 NM içi atış > %30 ve beraberlik < %60".

---

## 5. Önerilen sıra (v6.1)

1. **Önce ucuz ölçüm (eğitimsiz, dakikalar):** saha sınırı + C++ kovalama gazı 0.50 + NEZ atışlı öğretmen ile C++ turnuvasını
   yeniden koştur. Beraberlik %92'den belirgin düşmüyorsa RL'e geçmenin anlamı yok.
2. Ödül değişiklikleri (B1-B3) ve karne metrikleri (E).
3. Yeni öğretmenle BC, sonra `target_kl`'li PPO.

---

## Ek: kullanılan betikler

Geçici klasörde (yeniden başlatmada silinebilir):
`C:\Users\PC_10009 GD26\AppData\Local\Temp\claude\s\385629176548\scratchpad\v6_analiz\`

- `fuze_analiz.py`: her füze için atış menzili, ATA/TA, hedefin 20/40 s sonraki açısı, pitbull anı, en yakın geçiş, akıbet
- `ucak_analiz.py`: uçuş başına mesafe, açı, Mach, gaz, ajan karar dağılımı, C++ durum dağılımı
- `oldurme_zarfi.py`: savunan C++'a karşı öldürme menzili ölçümü
