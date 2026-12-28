# Ajan Günlüğü ve Model Arşivi (Tam Timeline)

En yeni deney en üstte olacak şekilde kronolojik günlük: **öncekinden neyi değiştirdik, ne sonuç aldık, ajan neyi suistimal etti / nerede zorlandı ve bir sonraki adımda neyi düzelttik.**  
Seçilmiş şampiyon modeller [`ajanlar/`](ajanlar/) altında `model.zip` + `model_bilgisi.json` + `common.yaml` olarak saklanır ve simülatörde tek komutla oynatılabilir.

---

## Özet Timeline (Yeniden Eskiye)

| # | Deney | Tarih | Depo / Commit | Eylem / Gözlem | Kırmızı (6–7) | 4. Test | 6. Test | 7. Sınav / Test | 8. Sınav / Test | Arşiv / Kayıt |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|
| 10 | `agent_v4` *(planlandı)* | — | `moduler` · `d5d59000` | `turns` (9×3×2) · ödül `+5/−5/−1` + kademeli ıska iadesi | `v4.1` | — | — | — | — | *(koşmadı)* |
| 09 | `donus_itki_atis_3` | 2026-12-17 | `moduler` · `f329e2d5` | `turns` (9×3×2) · itki ölçeği + `Mach<0.7` | `v4.1` | **%54** | %54 | %54 / **%50** | %62 (son: %50) / **%71** | `recordings/agent/donus_itki_atis_3` |
| 08 | `donus_itki_atis_2` | 2026-12-14 | `moduler` · `865e9202` | `turns` (9×3×2) · v2 (116) | `v4.1` | %8 | %54 | %50 / **%46** | %79 (son: %58) / **%42** | [`donus_itki_atis_2_s8`](ajanlar/donus_itki_atis_2_s8/model.zip) |
| 07 | `donus_itki_1` | 2026-12-12 | `moduler` · `aa8c358b` | `turn_throttle` (18×2) · v1 (122) | `v3` | %29 | %71 | %92 / **%96** | %92 (500k: %88) / *%17** | [`donus_itki_1_s7`](ajanlar/donus_itki_1_s7/model.zip), [`_s8`](ajanlar/donus_itki_1_s8/model.zip) |
| 06 | `main_test_6` (+`devam`/`selfplay`) | 2026-12-11..12 | `Workspace` · `cbf8b943` | `maneuvers` (10) · 114 girdi (`NEZ/DOR/MAR`) | `v3` | %54 | **%71** | %75 / **%54** | **%88** / *%17** | `Workspace/recordings/agent/main_test_6_devam` |
| 05 | `main_test_5` | 2026-12-11 | `Workspace` · `90bbdc63` | `maneuvers` (10) · `dl=+0.005` | `v2` | %8 | %12 | %33 / **%29** | %54 / %25 | `Workspace/recordings/agent/main_test_5` |
| 04 | `main_test_4` | 2026-12-10 | `Workspace` · `90bbdc63` | `maneuvers` (10) · `+4_bvr, +8_sp` | `v2` (sabırlı/baskıcı) | %25 | %25 | %25 / **%17** | %33 / — | `Workspace/recordings/agent/main_test_4` |
| 03 | `main_test_3` (+`devam`) | 2026-12-10 | `Workspace` · `a1a15660` | `maneuvers` (10) · `ms=-0.005` | `v2` | — | — | — | — | `Workspace/recordings/agent/main_test_3_devam` |
| 02 | `main_test_2` | 2026-12-10 | `Workspace` · `fd204cbb` | `maneuvers` (10) · `launch=-0.15` | `v1–v2` | — | — | %92 / — | — | `Workspace/recordings/agent/main_test_2` |
| 01 | `test_main` → `deneme1` | 2026-12-07..09 | `Workspace` · `8a0cb142` | `maneuvers` (10) · ilk gözlem | `v1` (sabit) | — | — | %100 / — | — | `Workspace/recordings/agent/deneme1_6_7` |

*\* `#06` ve `#07` 8. aşama bağımsız testleri eski `best_model`'i son havuza karşı test ettiği için `%17` çıkmıştı; `#08`'den itibaren 8. aşama bağımsız testi `final_model` ile koşar.*

---

## #10 — `agent_v4` (*planlandı* · `Workspace-moduler` · `d5d59000`)

- **Öncekinden ne değişti:**
  - **Sonuç ödülleri yeniden ölçeklendi:** vurma `+2.0 → +5.0`, vurulma `−2.0 → −5.0` (takas = 0), vuramama `−1.8 → −1.0`. Eski hâlde "kaçtı" (`−3.4`) "vuruldu"dan (`−2.8`) kötüydü; artık sıralama düşürdü (`+3.5`) > sağ kaldı (`−4.2` → kaçış ≈ `−2.5`) > vuruldu (`−6.8`). Risk oranı `19× → 1.5×`.
  - **Kademeli ıska iadesi (`MissileLedger`, yeni `iade` kalemi):** Iskalayan füzenin topladığı `datalink + pitbull` ödülü füze bitince geri alınır. Füzenin kırmızıya en yakın geçişi `≤ 0.25 NM` ise iade yok, `≥ 2 NM` ise tam iade, arası doğrusal. Iskalayan füzede en çok `0.15` kalır; atış + ıska cezasıyla hiçbir ıska kâr bırakmaz. Kırmızı düştükten sonra iade yok.
  - **Datalink tavanı:** füze başına en çok `0.10` datalink ödülü (`datalink_cap`, ≈ 40 s destek).
  - **Pasiflik her adımda:** `idle_exempt_in_flight: false`. Füze havadayken pasiflik muafiyeti kalktı; uzaklaşma (`retreat`) muafiyeti aynen duruyor. Ceza düz bir zaman maliyeti olduğu için oltalamayı ödüllendirmiyor.
  - **Manevra değişimi:** `−0.005 → −0.01` (sonuçlar ×2.5 olunca titremeye karşı göreli ağırlığı korunsun diye).
  - **`3_savunma`:** erken durdurma kapalı (`early_stop_exams: 999`), her zaman tam `200k` karar.
  - **`7_normal_dusman_genel` ve `8_self_play`:** `learning_rate 0.0003 → 0.00015`, `ent_coef 0.008 → 0.004`.
  - Aynı kalanlar: eylem/gözlem (`turns` 9×3×2, 116 girdi), kırmızı `v4.1`, itki ayarları (`throttle_entropy_scale 0.15`, `%75 askeri` bias, `Mach<0.70` cezası).
- **Dikkat (karşılaştırma):**
  - Ödül ölçeği değiştiği için `odul/*`, `rollout/ep_rew_mean` ve rapordaki `ödül` sütunu eski koşularla **karşılaştırılamaz**. Karşılaştırma ölçüsü: `hedef` (18 sabit uçuş), bağımsız test başarısı, isabet oranı, Rmax oranı.
  - Bu koşuda ödül, `3_savunma` süresi ve 7–8 öğrenme ayarları **birlikte** değişti; 7–8'deki bir iyileşmenin ödülden mi `lr/ent_coef`'ten mi geldiği tek başına ayrılamaz.
- **Beklenen / bakılacaklar:**
  - `7` Rmax oranı `0.59 → < 0.6`'nın belirgin altı; uçuş başına atış `3.0 → < 3`; füze başı isabet `%18 → yukarı`.
  - `odul/iade` eğitim boyunca küçülmeli (boşa atış azalıyor demek).
  - `ates/wez_at_orani` çökmemeli (çökerse ajan ateşten korkuyor).
  - `3_savunma` sonunda manevra entropisi `≈ 0.68`'e inmeli; `7`'de uçuş başı manevra değişimi `81 → ~45`.
  - Kırmızının isabeti ve `vuruldu` payı düşmeli (`7` testinde `12/24` vuruldu).
- **Sonuçlar:** *(koşu tamamlanınca doldurulacak)*

---

## #09 — `donus_itki_atis_3` (`2026-12-17` · `Workspace-moduler` · `f329e2d5`)

- **Öncekinden ne değişti:**
  - `throttle_entropy_scale: 0.15` (`policy.py` + `common.yaml`).
  - Yeni modelde `askeri` itkiye **`%75` başlangıç bias'ı** (`train.py`).
  - **Düşük Mach enerji cezası:** `Mach < 0.70` iken adım başı `-0.004` (`env/reward.py`).
  - `datalink: 0.005`, `pitbull: 0.06`, `ent_coef: 0.008` sabit bırakıldı (`#08` ile temiz A/B).
- **Sonuçlar:**
  - `1_atis` %100 (test %100) · `3_savunma` %100 (test %100, **125k'da erken bitti**) · `4_bvr_temel` %42 (**test %54**, `#08`: %8) · `6_normal_dusman` %75 (test %54)
  - **`7_normal_dusman_genel`: %54 (`450k`) · %50 bağımsız test** (24 uçuşta 12 düşürdü / 12 vuruldu, 3.0 füze/uçuş, Rmax oranı 0.59, pitbull %88, vuruş %18) · hedef ortalaması %45
  - **`8_self_play`:** en iyi %62 (`250k`), son %50 · bağımsız test **%71** (`son model`; sınav havuzu `#08`'den farklı, doğrudan karşılaştırılamaz)
- **Gözlem & Teşhis:**
  - **İyi (itki düzeltmesi çalıştı):** `Mach < 0.7` süresi `%32 → %0`, gaz `%86` askeri. `4_bvr_temel` testi `%8 → %54`. Yakıt hiçbir uçuşta sınır değil.
  - **Sıkıntı 1 (Uzak atış suistimali):** `7`'de atışların `%63`'ü `1.2×NEZ`'den uzak ve bu atışların isabeti `%0–3`; ilk füzenin isabeti `%0`, sıcak açıdan atışlarda `%2`. Sebep ödül: uzaktan atılıp ıskalanan füze `datalink (+0.15)` + pasiflik muafiyeti (`+0.10`) ile **net `+0.12`** kazandırıyordu; ıskaların `%69`'u net kârdaydı. İlk atış `156 s → 113 s`'ye öne kaydı.
  - **Sıkıntı 2 (Zayıf savunma):** Gelen füzeye karşı drag ancak `%29`; `7` testinde uçuşların yarısı vurularak bitti. Eski sonuç ödüllerinde "kaçtı" `−3.4`, "vuruldu" `−2.8` olduğu için hayatta kalmanın değeri neredeyse yoktu (risk oranı `19×`).
  - **Sıkıntı 3 (Manevra titremesi):** `7`'de uçuş başı manevra değişimi `46 → 81`. Kafa başına entropi ölçümü: manevra kafası `#08`'den daha kararsız (4. aşamada normalize entropi `0.57 → 0.75`). Kök neden `3_savunma`'nın `%100`'e erken ulaşıp `125k`'da bitmesi; aşama sonu manevra entropisi `0.87` (`#08`'de tam `200k` ile `0.68`). `ent_coef 0.008` sonraki aşamalarda bu açığı kapatmadı.
  - **Araç:** `explain.py` 3 kafalı modellerde itki adlarını iletmediği için açıklanabilirlik bölümü atlanıyordu (`116 / 113` uyumsuzluğu) → `d5d59000`'da düzeltildi.
- **Çıkarım → Sıradaki adım:** Iskalayan füzenin ara ödülünü geri al (en yakın geçişe göre kademeli), pasiflik muafiyetini kaldır, sonuç ödüllerini hayatta kalmayı değerli kılacak şekilde `+5/−5/−1`'e ölçekle; `3_savunma`'da erken durdurmayı kapat → `#10`.
- **Derin analiz:** `recordings/agent/donus_itki_atis_3/derin_analiz.html`

---

## #08 — `donus_itki_atis_2` (`2026-12-14` · `Workspace-moduler` · `865e9202`)

- **Öncekinden ne değişti:**
  - Eylem: 2 kafa (18×2) → **3 kafa** (`turns`: 9 dönüş + 3 itki `rölanti/orta/askeri` + ateş); gözlem `v2` (116 girdi).
  - Gaz değişimi ayrı ve ucuz (`throttle_switch: -0.002`).
  - Kırmızı (6–7): `v3` → **`v4.1`** (`hold_fire_on_cold`, `reserve_last_missile`).
  - Sınav: wez/dor/nez (8/8/8), 18 sabit uçuşluk `target_exam.yaml`, 8. aşama `final_model` testi, düşman etiketli uçuş klasörleri.
- **Sonuçlar:**
  - `1_atis` %100 · `3_savunma` %92 (test %96) · `4_bvr_temel` **%17 (test %8!)** · `6_normal_dusman` %62 (test %54)
  - **`7_normal_dusman_genel`: %50 (`0. karar`) · %46 bağımsız test** (-0.47, 3.0 füze/uçuş, %17 isabet)
  - **`8_self_play`:** en iyi %79 (`300k/400k`, hedef %61), son %58 · bağımsız test **%42** (`son model`)
- **Gözlem & Teşhis:**
  - **İyi:** Manevra titremesi yarıya indi (`63 → 31`), 600 s Meksika açmazı bitti (`0 atış_yok`), gerçek BVR zamanında (`90–139 s`) angajmana girip füzelerini güdümledi.
  - **Sıkıntı 1 (İtki entropi tuzağı):** `policy.py` itki kafasına `1.0× ent_coef` bastığı için uçuşun **%48.4'ünde** `orta/rölanti` seçti → hız **`282–340 kt` (`Mach 0.47–0.51`)**'ye çöktü. 8. aşamada 19/24 vuruş yapmasına rağmen 5 uçuşta düşük enerji yüzünden trade oldu.
  - **Sıkıntı 2 (`4_bvr_temel` darboğazı):** Aynı düşmanda 3 kafayla `4g` savunma öğrenilemedi (`sol/sağ 4g = %2.6`), 6–7'ye kırık politikayla girdi (`düşman füzeleri %7`).
  - **Sıkıntı 3 (Pitbull yüksek, vuruş düşük):** Düşük hız + uzak menzil (`0.61–0.71 Rmax`) atışları pitbull'a girse de (`%82–99`) terminalde enerjisi bitti (`vuruş %13–22`).
- **Çıkarım → Sıradaki adım:** 3 kafada itkiyi dizginle (`throttle_entropy_scale: 0.15`, `%75 askeri` başlangıç bias'ı, `Mach < 0.70` düşük enerji cezası `-0.004`); `datalink/pitbull` sabit tutularak önce itki etkisi izole edilsin. Aynı koda `turn_throttle` (18×2) geri eklenip `v4.1` karşısında adil A/B testi yapılsın.
- **Sim'de dene:**
  ```powershell
  .venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --controller blue=model:ajanlar\donus_itki_atis_2_s8\model.zip --controller red=stage:7_normal_dusman_genel@v4.1
  ```

---

## #07 — `donus_itki_1` (`2026-12-12` · `Workspace-moduler` · `aa8c358b`)

- **Öncekinden ne değişti:** Sabit 10 manevradan **18 birleşik dönüş-itki eylemine** (`turn_throttle`: 9 dönüş × askeri/rölanti) geçildi; gözlem `v1` (122 girdi); `6` ve `7` aşamaları `800k` karar, `8_self_play` `500k` karar.
- **Sonuçlar:**
  - `1_atis` %100 · `3_savunma` %100 · `4_bvr_temel` %67 (test %29) · `6_normal_dusman` %96 (test %71)
  - **`7_normal_dusman_genel`: %92 sınav · %96 bağımsız test** (+1.38 ödül, 23/24 düşürdü, uçuş başı 1.2 füze, %100 pitbull, %79 isabet!)
  - **`8_self_play`:** `200k` %92, `500k` %88 (güçlü havuza karşı 14/15 self-play)
- **Gözlem & Teşhis:**
  - **İyi:** 7. aşama bağımsız test `%54 → %96` fırladı; gelen füzeye duyarlılık `%25` (91 kırmızı füzesinden yalnızca 2 isabet).
  - **Suistimal ("Matador"):** `v3` kırmızı kaçana (`cold`) ve son füzeye de attığı için ajan `337 s` bekleyip Kırmızıyı boşaltıyor, sonra `0.36–0.47 Rmax`'tan tek füzeyle indiriyordu.
  - **Sıkıntı:** Self-play'de iki sabırlı model `75–83 NM`'de 600 s boyunca hiç atmadan bekledi (`atış_yok`). 7. aşamadaki 2 kayıp da `39k ft`'te düşük hız (`507 kt`) + atışsız vurulma. 8. aşama bağımsız testi eski `200k` `best_model`'i son havuza karşı test ettiği için `%17` çıktı.
- **Çıkarım → Sıradaki adım:** Kırmızıyı **`v4.1`**'e yükselt (`hold_fire_on_cold`, `reserve_last_missile`, `AIM120C_KILL_COLD`) → Matador açığını kapat; gazı ayrı 3. kafa (`rölanti/orta/askeri`) yap; sabit hedef sınavı (`target_exam.yaml`) ve 8. aşama `final_model` testini ekle.
- **Sim'de dene:**
  ```powershell
  .venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --controller blue=model:ajanlar\donus_itki_1_s7\model.zip --controller red=stage:7_normal_dusman_genel@v4.1
  ```

---

## #06 — `main_test_6` → `devam` → `devam2` → `selfplay` (`2026-12-11..12` · `cbf8b943`)

- **Öncekinden ne değişti:**
  - **114 girdili gözlem** (dinamik `NEZ / DOR / MAR / WEZ` oranları + TTI sıralı tehditler), `[256, 256]` MLP, `launch: -0.10`.
  - **Kırmızı `v3`:** her atışta `wez / dor / nez` doktrini, MAR histerezisi, Winchester Blue'yu avlama.
  - `main_test_6_devam2`'de self-play havuzunun boş kalma bug'ı yakalandı → `main_test_6_selfplay`'de başlangıç modeli havuza eklenip başarı `≥ %60` kuralı getirildi.
- **Sonuçlar:**
  - `1_atis` %100 · `3_savunma` %100 (test %92) · `4_bvr_temel` %58 (test **%54**)
  - **`6_normal_dusman`: %75 sınav · %71 bağımsız test** (+0.37)
  - **`7_normal_dusman_genel`:** `50k`'da **%75 (+0.47)** (`265k`'da kesildi; bağımsız test **%54**)
  - **`8_self_play` (`main_test_6_selfplay`):** gerçek self-play ile `%42 → %88 (+1.14 @ 225k)`!
- **Gözlem & Teşhis:**
  - **İyi:** Büyük kırılma! `NEZ / DOR / MAR` girdileri ve `launch: -0.10` ile genelleme `%12 → %71` (6. aşama) ve `%29 → %54` (7. aşama) sıçradı.
  - **Sıkıntı:** 10 sabit taktik manevra (`crank`, `notch`, `out`...) arasında sık geçiş (`manevra değişimi -0.46`) ve uzak menzilde erken atış (`Rmax 0.66`).
- **Çıkarım → Sıradaki adım:** Modüler repo (`Workspace-moduler`) kur; sabit taktik manevralar yerine ajana doğrudan **dönüş G + gaz (`turn_throttle`, 18 eylem)** kontrolü ver.

---

## #05 — `main_test_5` (`2026-12-11` · `90bbdc63`)

- **Öncekinden ne değişti:** `datalink: 0.0 → 0.005` açıldı (`launch: -0.15` hâlâ kaldı).
- **Sonuçlar:** `1` %100 · `3` %100 · `4_bvr_temel` %42 (test **%8**) · `6_normal_dusman` %12 (test **%12**) · `7_normal_dusman_genel` %33 (test **%29**) · `8_self_play` %54 (test **%25**).
- **Gözlem & Teşhis:**
  - **Sıkıntı:** `launch: -0.15` cezası çok ağır olduğu için ıskalayan atışın beklenen değeri aşırı negatife düştü → **ateş kararı çöktü**, ajan ateş etmekten korkup vuruldu.
  - Ayrıca ajanın gözleminde `NEZ / DOR / MAR` yoktu; kırmızı ise sabit menzil oranıyla öngörülebilir atıyordu.
- **Çıkarım → Sıradaki adım:** `launch: -0.15 → -0.10` indir; C++'tan **dinamik `NEZ / DOR / MAR / WEZ`** hesabını hem gözleme (114 girdi) hem kırmızı pilota (**`v3`**) ekle; ağı `[256, 256]` yap; kırmızıda `OUT ↔ RECOMMIT` bug'ını (MAR histerezisi) ve Winchester avlamasını düzelt.

---

## #04 — `main_test_4` (`2026-12-10` · `90bbdc63`)

- **Öncekinden ne değişti:** Yeni 6 aşamalı müfredat (`1_atis → 3_savunma → 4_bvr_temel → 6_normal_dusman → 7_normal_dusman_genel → 8_self_play`), kırmızı `v2` (sabırlı/baskıcı 12/12).
- **Sonuçlar:** `1` %100 · `3` %100 · `4_bvr_temel` %50 (test **%25**) · `6_normal_dusman` %75 (test **%25**) · `7_normal_dusman_genel` %25 (test **%17**) · `8_self_play` %33.
- **Gözlem & Teşhis:**
  - **Sıkıntı:** `6_normal_dusman`'da sınav `%75` iken bağımsız test `%25`'e çakıldı (ağır overfitting). `datalink: 0.0` olduğu için ajan attığı füzeyi desteklemeyi öğrenemedi.
- **Çıkarım → Sıradaki adım:** `datalink: 0.005` adım ödülünü geri aç.

---

## #03 — `main_test_3` + `main_test_3_devam` (`2026-12-10` · `a1a15660`)

- **Öncekinden ne değişti:** `maneuver_switch: -0.005` ve 24 uçuşluk bağımsız test (tohum 5000) eklendi; kırmızı `v2` (sabırlı/baskıcı) devreye alındı.
- **Sonuçlar:** `1_atis` %100 (test %100) · `2_atis_menzili` %100 (test %100) · `3_savunma` %83 (test %83) · `5_tek_fuzeli` %100 (test %92) · `6_normal_dusman` **%42** (yarıda kaldı).
- **Gözlem & Teşhis:**
  - **Sıkıntı:** Tek füzeli düşmandan çok füzeli `v2` kırmızıya (`6_normal_dusman`) geçiş çok sert oldu.
- **Çıkarım → Sıradaki adım:** Müfredatı sadeleştirip köprü aşama **`4_bvr_temel`** ve son aşama **`8_self_play`** ekle.

---

## #02 — `main_test_2` (`2026-12-10` · `fd204cbb`)

- **Öncekinden ne değişti:** `launch: -0.10 → -0.15`, `5_tek_fuzeli_dusman` aşaması eklendi.
- **Sonuçlar:** `1_atis` %100 · `2_atis_menzili` %100 · `3_savunma` %83 · `4_rastgele_atan` %92 · `5_tek_fuzeli` %100 · `6_normal_dusman` %100 · `7_normal_dusman_genel` **%92**.
- **Gözlem & Teşhis:**
  - **Sıkıntı:** Ajan çok sık manevra değiştirip zikzak yapıyordu (`maneuver_switch` cezası henüz yoktu) ve sınav skoru bağımsız tohumda doğrulanmıyordu.
- **Çıkarım → Sıradaki adım:** `maneuver_switch: -0.005` cezası ve aşama sonu bağımsız nihai test (tohum 5000) ekle.

---

## #01 — `test_main` → `deneme1` / `deneme1_6_7` (`2026-12-07..09` · `8a0cb142`..`563556e4`)

- **Ne denendi:** İlk RL altyapısı, 10 taktik manevra (`hold, pure pursuit, crank, notch, drag, out, dön`) + tetik maskeli ateş kafası ve 7 aşamalı ilk müfredat (`1_atis` → `7_normal_dusman_genel`). `zincir_deneme` / `duman_testi` kısa duman testlerinin ardından ilk tam koşular.
- **Konfig:** `maneuvers` (10) · `test_main`: `down=+1.0, launch=-0.18, pit=0.10, dl=0.002` → `deneme1`: `down=+2.0, launch=-0.10, pit=0.06, dl=0.0` · kırmızı `v1` (sabit, öngörülebilir).
- **Sonuçlar:** `deneme1` + `deneme1_6_7`: 1, 2, 4, 5, 6, 7. aşamaların tamamında **%100** (`3_savunma %67`).
- **Gözlem & Teşhis:**
  - **İyi:** Müfredat ve PPO'nun BVR ortamında öğrenebildiği ilk kez kanıtlandı (`down=+2.0, launch=-0.10` ölçeği çok daha temiz oturdu).
  - **Sıkıntı:** Bağımsız test yoktu ve `v1` kırmızı çok sabit/öngörülebilir uçuyordu — yüksek skorlar gerçek genellemeyi göstermiyordu.
- **Çıkarım → Sıradaki adım:** Kırmızı pilotu zorlaştır, `5_tek_fuzeli_dusman` köprüsünü ekle ve gereksiz füze harcamayı kesmek için `launch=-0.15` dene.

---

## Yeni Günlük Girişi Şablonu

```markdown
## #11 — `<deney_adı>` (`YYYY-AA-GG` · `<depo>` · `<commit>`)

- **Öncekinden ne değişti:**
  - ...
- **Sonuçlar:**
  - `1_atis` ... · `3_savunma` ... · `4_bvr_temel` ... · `6_normal_dusman` ...
  - **`7_normal_dusman_genel`:** ...
  - **`8_self_play`:** ...
- **Gözlem & Teşhis:**
  - **İyi:** ...
  - **Suistimal / Sıkıntı:** ...
- **Çıkarım → Sıradaki adım:** ...
- **Sim'de dene:**
  ```powershell
  .venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --controller blue=model:ajanlar\<ad>\model.zip --controller red=stage:7_normal_dusman_genel@v4.1
  ```
```
