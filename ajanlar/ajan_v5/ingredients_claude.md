# Ajan Tarifi: `ajan_v5`

> **Bu taslak hakkında:** Claude tarafından 2026-12-28'de, eğitimden önce, `workspace-sade`'in o günkü kodundan ve ayar
> dosyalarından çıkarıldı. Gemini ile belirlenen yeni ajan değişiklikleri (müfredat, itki kademeleri, potansiyel ödül,
> taklit aşaması vb.) **henüz işlenmedi**. Bunlar kesinleşince ilgili bölümler güncellenmeli.

> **Bu dosya nedir?** Bir ajanın bütün "malzemelerinin" tek yerdeki kaydı: model, ödül, eylemler, girdiler, eğitim
> planı ve değerlendirme. **Eğitimden önce** doldurulur ve `ajanlar/<ajan_adı>/ingredients.md` olarak saklanır.
> **Kurallar:**
> - Değerler ayar dosyalarından kopyalanır, hafızadan yazılmaz. Her bölümde değerin kaynağı belirtilir.
> - Bilinmeyen ya da henüz karar verilmemiş alanlar `—` olarak bırakılır. Tahmin yazılmaz.
> - Eğitim başladıktan sonra değişen her şey yukarıdaki değerlere dokunulmadan **8. Sapmalar** bölümüne yazılır.

## 0. Kimlik

| Alan | Değer |
|---|---|
| Ajan adı | `ajan_v5` |
| Durum | planlandı |
| Tarih | 2026-12-28 |
| Depo / commit | `workspace-sade` · `291372e` |
| Üzerine kurulduğu model | — (sıfırdan) |
| Bilgi modeli | **Tam bilgi** (`sensors: false`: düşman ve düşman füzeleri gerçek konumla) |
| Boyut | 2D: yatay manevra, irtifa komutu yok (her uçak kendi başlangıç irtifasında kalır) |
| Gözlem sürümü | `bvr-gozlem-3`, 80 girdi (⚠ bu ad `Workspace-moduler`'de başka bir düzene ait; benzersiz bir ad seçilmeli, ör. `tam-1`) |
| Hipotez | — (bu ajanla neyi test ediyoruz? tek cümle. Ör. "Yeni müfredat, v4.3'ün %67'lik test başarısını geçer.") |

> **Hipotez neden zorunlu:** Her ajan tek bir soruya cevap aramalı. Aynı anda birden fazla şey değişirse,
> sonuçta hangi değişikliğin etkili olduğu ayrılamaz.

## 1. Ajan (model)

> Kaynak: `common.yaml` (üst blok ve `training_defaults`), `stages/*/train.yaml`, `training/train.py`, `training/policy.py`

- **Algoritma:** PPO (stable-baselines3 2.9.2) + özel maskeli politika `MaskedActorCriticPolicy`
  - `sb3_contrib.MaskablePPO` **değil**. Maske kendi sınıfımızda: tetik kilitliyken "at" logit'i −1e8 yapılır.
- **Hafıza:** yok (MLP). Elle verilen hafıza: son eylem, atış bekleme, atış onay sayacı.
- **Ağ:** aktör [256, 256], kritik [256, 256]; ayrı ağlar; aktivasyon Tanh (SB3 varsayılanı)
- **Karar adımı:** 2 s (24 tick × 1/12 s)
- **gamma:** 0.995
- **GAE λ:** 0.95 · **clip:** 0.2 · **vf_coef:** 0.5 · **max_grad_norm:** 0.5 (SB3 varsayılanları, kodda ayarlanmıyor)
- **Öğrenme hızı (lr):** 3e-4 (1–6. aşama) · 1.5e-4 (7–8. aşama)
- **Entropi katsayısı:** 0.004 (varsayılan) · 0.008 (4. ve 6. aşama)
  - Kafa çarpanları: itki × 0.15 · ateş × 0.05 (varsayılan) / × 0.15 (4, 6, 7, 8. aşama)
- **Paralel ortam:** 14 · **n_steps:** 512 (güncelleme başına 14 × 512 = 7.168 karar) · **batch:** 256 · **epoch:** 10
- **Başlangıç eğilimleri:** P(at) = 0.45 (tetik açıkken) · P(askeri gaz) = 0.75
- **Tohum:** 0

## 2. Ortam

> Kaynak: `stages/*/scenario.yaml`, `common.yaml`

- **Simülatör:** `bvr-sim` (Python) + JSBSim F-16, iki taraf da F-16; fizik adımı 1/120 s, tick 1/12 s
- **Füze:** AIM-120C5 · mavi 4 · kırmızı aşamaya göre (6. Eğitim tablosu)
- **Sensörler:** kapalı. Füze uyarıları gerçek veri (`source: truth`), RWR boş.
- **Saha sınırı:** yok
- **Atış onayı:** art arda 2 kez "at" · **salvo bekleme:** 10 s

## 3. Ödül fonksiyonu

> Kaynak: `common.yaml → reward`, hesaplama `env/reward.py`. Değerler bütün aşamalarda aynı.

**Bölüm sonu**
- vurma (kırmızı düştü): **+5.0**
- vurulma (mavi düştü): **−5.0**
- takas (ikisi de düştü): **0** (ayrı bir terim yok: +5 − 5)
- kimse düşmedi (mavi sağ, kırmızı sağ): **−1.0**

**Olay (gerçekleştiği adımda)**
- atış: −0.10 (her atış)
- atış açısı: |ATA| ≤ 15° ise +0.02, değilse −0.05
- ıska: −0.10
- pitbull: +0.06 (füze başına bir kez)
- datalink kopması (pitbull'dan önce): −0.25
- iade: ıskalayan füzenin topladığı datalink + pitbull ödülü geri alınır. Füze kırmızıya 0.25 NM ya da daha yakın
  geçtiyse iade yok, 2 NM ya da daha uzak geçtiyse tam iade, arası doğrusal. Iskalayan bir füzede en çok 0.15 kalabilir.

**Sürekli (adım başı)**
- pasiflik (zaman maliyeti): −0.002
- datalink desteği: +0.005 (güdülen her füzem için; füze başına en çok 0.10)
- uzaklaşma (havada füze yokken |ATA| > 90°): −0.015
- manevra değişimi: −0.01
- itki değişimi: −0.002
- düşük enerji (Mach < 0.70): −0.004

**Potansiyel (PBRS):** yok

**Sonuç merdiveni kontrolü** (literatürden kural: ölmek/takas, hayatta kalmaktan yüksek ödüllendirilmemeli)
- Olması gereken: düşür > kimse düşmedi > takas > vurulma
- Bu ajanda: düşür (+5) > **takas (0) > kimse düşmedi (−1)** > vurulma (−5) → ⚠ **kural ihlali**

## 4. Çıktı kafaları [9, 3, 2]

> Kaynak: `env/actions.py`. Kafa sırası modelin parçasıdır: değiştirilirse eski modeller açılmaz.

- **manevra (9):** sol 4g · sol 3g · sol 2g · sol 1.5g · düz · sağ 1.5g · sağ 2g · sağ 3g · sağ 4g
- **itki (3):** rölanti 0.10 · orta 0.30 · askeri 0.50 (sim gaz değeri; 0.5 = art yakıcısız askeri güç)
- **atış (2):** atma · at (maskeli: WEZ, radar gimbal'i, hazır füze ve salvo bekleme süresi uygunsa açılır)

## 5. Girdiler (80)

> Kaynak: `env/observation.py`. Parantezde ölçek var. Gözlem vektöründeki gerçek sıra burada yazılandan farklı;
> sıra için koda bakılmalı. Açılar sin/cos çifti olarak verilir.

**Ortam (1)**
- geçen süre (/ atış süre sınırı)

**Kendi (11)**
- irtifa (/ 40.000 ft) · Mach (/ 2) · g (/ azami g) · yatış sin/cos
- tırmanma (uçuş yolu açısının sinüsü) · dönüş hızı (/ 20 °/s) · ileri ivme (g)
- yakıt oranı (0..1) · savaş irtifasına göre irtifa (/ 10.000 ft)
- tetik açık (0/1)
- **füze (18)**
  - rafımda hazır (/ 6) · havadaki kendi füzem (/ 6)
  - füzem 1–2 (hedefe kalan süreye göre sıralı), her biri 8 girdi:
    - var mı · Mach (/ 4) · güdümlü (datalink ya da arayıcı) · pitbull · yenildi
    - hedefe menzil (/ 100 NM) · hedefe kalan süre (/ 60 s) · pitbull'a kalan menzil (/ 30 NM, en çok 1.5)

**Düşman (14)**
- görünür mü (sensörsüz modda hep 1) · menzil (/ 100 NM) · ATA sin/cos · irtifa farkı (/ 10.000 ft)
- TA sin/cos · hız (/ 1000 kt) · kapanma (/ 2500 kt) · radar payı (düşmanın radar gimbal'ine göre)
- menzil / Rmax'ım · menzil / NEZ'im · menzil / düşmanın NEZ'i · menzil / MAR'ım (hepsinin tavanı 5)
- **füze (22)**
  - düşmanın attığı (/ 6) · havadaki düşman füzesi (/ 6)
  - tehdit 1–2 (bana varma süresine göre sıralı, 1. yuva en tehlikelisi), her biri 10 girdi:
    - var mı · menzil · ATA sin/cos · irtifa farkı · Mach (/ 4) · kapanma
    - kalan süre (/ 60 s, tavan 120 s) · pitbull · yenildi

**Geçmiş (14)**
- önceki manevra (one-hot, 9) · önceki itki (one-hot, 3)
- atış bekleme (kalan salvo süresi / 10 s) · atış onay sayacı (0..1)

> **Not (girdi ölçümü, 2026-12-28):** Eski 116 girdilik `agent_v4.3` modeli üzerinde yapılan karıştırma testinde,
> sadeleştirmede çıkarılan "füzenin hız yönü (sin/cos)" girdisi 116 girdinin en önemli 3.'sü çıktı. Bu bilgi 80 girdilik
> düzende yok ve kalan girdilerden geri hesaplanamıyor (özellikle füzenin sağa mı sola mı uçtuğu). Eğitimden önce geri
> eklenmesi önerilir (2 yuva × sin/cos = 4 girdi).

## 6. Eğitim

> Kaynak: `stages/*/episode.yaml` ve `train.yaml`, `packages/bvr-pilots/pilotlar/`.
> Taklit öğrenme ya da üzerine eğitim varsa her aşama ayrı satır olarak yazılır (ör. "2D'de eğitildi → 3D'ye aktarıldı").
> Rakiplerin sürümleri ve karışım oranları mutlaka yazılır.

- **Tür:** müfredat, sıfırdan · taklit yok · son aşama self-play
- **Toplam karar bütçesi:** en çok 2.8M

| # | Aşama | Rakip | Kırmızı füze | Başlangıç menzili | Atış süresi | Karar bütçesi | Notlar |
|---|---|---|---|---|---|---|---|
| 1 | `1_atis` | aşamanın kendi pilotu (`pilot.py`): kovalar, ateş etmez, kaçmaz | 0 | 15–45 NM | 120 s | ≤ 200k | Mavinin burnu ±40° sapık başlar. Başarı: düşürdü |
| 2 | `3_savunma` | aşamanın kendi pilotu (`pilot.py`): ilk tick'te atar, crank, recommit | 1 | 25–55 NM | 180 s | 200k (erken durdurma kapalı) | %10 `1_atis` karışımı. Başarı: kaçtı ya da düşürdü |
| 3 | `4_bvr_temel` | `pilot_temel` | 2–3 | 60–80 NM | 600 s | ≤ 300k | Entropi 0.008, ateş × 0.15. %10 `3_savunma` karışımı |
| 4 | `6_normal_dusman` | `pilot_v4.1` | 2–5 | 80 NM | 600 s | ≤ 800k | Entropi 0.008, ateş × 0.15. %5 `3_savunma` karışımı |
| 5 | `7_normal_dusman_genel` | `pilot_v4.1`, rastgele geometri (irtifa 15–40k ft, hız 470–700 kt, yön ±60°) | 4 | 40–90 NM | 600 s | ≤ 800k | lr 1.5e-4, entropi 0.004, ateş × 0.15. %5 `3_savunma` + %10 `6_normal_dusman` karışımı |
| 6 | `8_self_play` | %70 kendi havuzu (sınavda ≥ %60 alan son 6 model), %30 çapa `pilot_v4.1` | 4 | 40–90 NM | 600 s | 500k (erken durdurma kapalı) | lr 1.5e-4, entropi 0.004, ateş × 0.15 |

- **Aşama geçişi:** Aşama sınavı arka arkaya 2 kez başarı oranı ≥ 1.0 olursa aşama erken biter. Olmazsa karar bütçesi
  dolunca biter.
- **Üzerine eğitim geçmişi:** yok

## 7. Değerlendirme

- **Ana ölçüt:** — (henüz karar verilmedi. Seçenekler: C++ otopilota karşı 100 maç / self-play turnuvası / ikisi birden)
- **Kodda hazır olan ölçümler:**
  - aşama sınavı: 12 uçuş (6–8. aşamada 24), tohum 1000. `best_model` bununla seçilir.
  - hedef sınavı: `target_exam.yaml`, 18 sabit uçuş. Bütün eğitimlerde aynı, eğitimler arası karşılaştırma için.
  - bağımsız test: 24 uçuş, tohum 5000. Seçime girmez.
- **Kıyas çizgisi:** `agent_v4.3`, 7. aşama bağımsız test **%67** (24 uçuşta 16 düşürdü)
- **Başarı kapısı:** — (ör. "7. aşama bağımsız testte ≥ %67 ve vurulma ≤ 5/24")

## 8. Sapmalar ve sonuçlar (eğitim sırasında ve sonrasında doldurulur)

- **Sapmalar:** — (eğitim sırasında değişen her ayar: ne, ne zaman, neden)
- **Sonuçlar:** — (aşama başına sınav, hedef ve test sonuçları; ayrıntılı günlük için `AJAN_ARSIVI.md`)
