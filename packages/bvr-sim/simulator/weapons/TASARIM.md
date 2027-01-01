# Füze tasarımı

Füze 3 serbestlik dereceli bir nokta kütledir. Her fizik adımında sırayla: hedef bilgisi, güdüm ivmesi, kuvvetler, hareket, isabet ya da bitiş.

| Dosya | İçerik |
|---|---|
| [missile.py](missile.py) | İtki, sürükleme, dönüş kaybı, yerçekimi, G sınırı; atış ve uçuş sonu |
| [seeker.py](seeker.py) | Hedef bilgisi: veri bağı, tahmin, füzenin kendi arayıcısı |
| [guidance.py](guidance.py) | Oransal seyrüsefer (PN) ve yerçekimi telafisi |
| [fuze.py](fuze.py) | Yakınlık tapası: isabet ya da ıska |
| [data/missiles/](../data/missiles) | Füze profilleri (`aim120c5`, `aim120b_oprf`) |
| [tests/test_missile.py](../tests/test_missile.py) | Testler |

**Bilinen sınır:** Sürükleme katsayısı (OPRF) ile motor verisi (analiz) farklı kaynaklardandır. Füzenin menzili ölçüldü
([menzil_tarama.py](../tools/menzil_tarama.py), sonuçlar `projects/otopilot-cpp/olcumler/faz4_olcum/`), ama sürükleme
analizdeki menzillere (s.31–37) göre kalibre edilmedi.

Veri kaynakları: [KAYNAKLAR.md](../KAYNAKLAR.md) (özet veri tablosu `FUZE_VERI_TABLOSU.md` yalnız git geçmişinde; orada "Veri tablosu" satırı).
Her sayının kaynağı belirtilir; kaynağı olmayanlar gerekçesiyle "geçici" diye işaretlidir.

## Veri seçimi (karar 2026-11-12)

- **Motor ve kütle:** *AIM-120C-5 Performance Assessment* rev 2 (Tyrell, Funk, Marton, 2014; açık analiz, künye [KAYNAKLAR.md](../KAYNAKLAR.md)). Toplam 157 kg, itici 51.26 kg, itki 16771.9 N, yanma 7.75 s (s.5–8). Resmi atış kütlesiyle (C-5/6/7 356 lb = 161.5 kg) uyumlu.
- **OPRF değerleri** (2700 lbf × 10 s + 280 lbf × 18 s, 291 lb) `data/missiles/` içinde alternatif profil olarak tutulur.
- **Sürükleme:** OPRF `drag()` Mach eğrisi (`missile-code.nas`) ve OPRF `drag-coeff` (0.3). Referans alanı C-5 profilinde 7 inç çaptan, OPRF profilinde `cross-section-sqft`'ten.
- **Kurallar:** OPRF (`missile-code.nas`, `station-manager.nas`, `f16-payload.xml` `<aim-120>`).

## Hareket (3-DOF nokta kütle, ECEF)

- Durum: ECEF konum ve hız, kütle. Yerçekimi Dünya merkezine doğru (WGS84). Konumdan jeodezik enlem/boylam/irtifa standart dönüşümle; düz dünya yok (60 km'de ~280 m hata verirdi).
- Hız değişimi: itki (hız yönünde, yanma süresince) − sürükleme − yerçekimi. Kütle yanma boyunca doğrusal azalır.
- Dönüş: güdüm ivme komutu (hıza dik), azami G ile kırpılır. Azami G hava yoğunluğuyla azalır (OPRF `maxG()`). İsteğe bağlı kaldırma sınırı (`lift_g_per_kpa`, varsayılan kapalı): azami G dinamik basınçla orantılı, yavaşlamış füze sert dönemez (analiz Şekil 26: 10 km’de 0.30 g/kPa). Dönüşün enerji maliyeti: OPRF `energyBleed()` tablosu.
- Atmosfer: ISA (US Standard Atmosphere 1976): yoğunluk, ses hızı.
- Adım: uçakla aynı fizik adımı (1/120 s).

## Güdüm ve arayıcı (OPRF AIM-120 davranışı)

| Durum | Kural | Kaynak |
|---|---|---|
| Veri bağı | Atan uçak hedefi radar görüş bölgesinde tutuyorsa (gövde ekseninden ±60° azimut ve yükseklik) füze hedefin gerçek konumunu ve hızını alır | OPRF `apg-68.nas` field of regard ±60°; `missile-code.nas` `guidance == "sample"` |
| Tahmin | Ölçüm yoksa son ölçüm + hız × geçen süre; irtifa son değerde | `missile-code.nas` `guide()` dead-reckon |
| Pitbull | Füzenin tahmin ettiği hedef konumuna mesafe < 10 NM → kendi arayıcısı | `station-manager.nas` AIM-120 |
| Arayıcı | Hedef füze ekseninden ±67.5° (toplam 135°) ve 38.8 NM içinde → gerçek hedef konumu; değilse güdüm yok, yeniden yakalamayı dener; kaybedilen hedef ±62.5°'ye (5° pay) dönünce yakalanır | `f16-payload.xml` seeker-field-deg, max-fire-range-nm (detect-range tanımsız); 5° pay tasarım tercihi (kenarda kilit her adım gidip geliyordu) |
| Notch | Arayıcıda yok (karar 2026-11-12) | — |
| Güdüm yasası | PN, sabit N = 3 (OPRF varsayılanı) + yerçekimi telafisi | `missile-code.nas` `proportionality-constant` |
| Loft | Yok (OPRF AIM-120 loft-altitude = 0) | `f16-payload.xml` |
| Azami G | 30 (deniz seviyesi; irtifayla azalır) | `f16-payload.xml` max-g |
| Güdüm için en düşük hız | Mach 0.6 altında güdüm yok | `f16-payload.xml` min-speed-for-guiding-mach |
| Kurulma | 1.6 s | `f16-payload.xml` arming-time-sec |
| Tapa | Kurulduktan sonra mesafe 250 m içinde artmaya başlarsa füze geçmiştir: iki adım arası en yakın geçiş < 65 m → isabet, değilse ıska (kayıp) | `missile-code.nas` proximity_detection / explode; `f16-payload.xml` max-report-distance |
| Bitiş (kayıp) | Yanma bittikten sonra hız < güdüm alt sınırı; ya da kendini imha süresi (`aim120c5` 150 s, `aim120b_oprf` 110 s); ya da yere çarpma. O anda hedef tapa yarıçapı içindeyse isabet sayılır | `f16-payload.xml` self-destruct-time-sec 110 s (OPRF notu: "guess"); 150 s tasarım seçimi (10 km'de Mach 0.6 sınırına kadar uçabilsin); bitişteki isabet kuralının kaynağı kayıtlı değil |

İsabette hedefin `health` değeri 1 azalır (eski sim davranışı). Ölen uçak uçmaya devam eder; bilinen bir sadeleştirmedir.

## Arayüz

- `Simulation.fire(shooter_id, target_id)`: hazır füzeyi atanın konumu, hızı ve yönüyle başlatır → True.
- Her fizik adımında havadaki füzeler ilerler.
- `read_state()["missiles"]`: eski şema. `kinematics`, uçaktaki alanların aynısı; `roll_deg` = 0.
- Kayıt: füze CSV'si eski adla, `AIM-120 AMRAAM ({name}--{key}--{slot}) [{team}].csv`, uçakla aynı sütunlar + `missile_time_s`. Yeni sütun: `guidance_mode` (datalink / inertial / seeker / none).
- Olaylar: `missile_launched`, `missile_hit`, `missile_lost`; yeni: `missile_pitbull`.
