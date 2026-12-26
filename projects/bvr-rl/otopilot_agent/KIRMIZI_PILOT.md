# Kırmızı Pilot — Hap Özet

Kırmızı uçak her tick (`1/12 s`) kendi `Picture`'ına bakıp kurallı bir manevra seçer (ajan gibi 2 s beklemez).
Kod: kurallı pilotlar ve manevralar `packages/bvr-pilots/bvr_pilots/pilots.py` ve `maneuvers.py`; pilotların ayarları
`packages/bvr-pilots/pilotlar/<ad>.yaml`. Aşamanın hangi pilotu kullandığı ve füze sayısı `stages/<aşama>/episode.yaml`'da
(`enemy_pilot`, `enemy_missiles`; dosyaya sığmayan pilotlar `stages/<aşama>/pilot.py`; `projects/bvr-rl/otopilot_agent/` altında).

**Ortak Fizik (`bvr_pilots/maneuvers.py`):**
- `Out` hariç tüm manevralar askeri güç (`MRT = 0.50`) ve savaş irtifasını (bölüm başlangıç irtifası) korur; `Out` dönüşte art yakıcı (`1.00`) açar ve `3300 ft` alçalır, sonraki manevra uçağı geri tırmandırır.
- G sınırları: `Crank 2 g`, `Notch / Drag / Out / Pump / Pure Pursuit / Recommit 4 g` (maviyle eşit).

---

## 1. Aşamalara Göre Kırmızı

| Aşama | Pilot | Füze | Davranış Özeti |
|---|---|---:|---|
| **`1_atis`** | `ReactingPilot` | 0 | Kovalar; mavinin füzesi havadayken rastgele tarafa `crank` yapar (datalink kopan kör atış ıskalar). |
| **`3_savunma`** | `ShooterPilot` | 1 | İlk tick'te atar, pitbull'a kadar `crank`, sonra `pump`, füze bitince `recommit` ile döner. |
| **`4_bvr_temel`** | `NormalPilot` | 2–3 | `0.50–0.75 Rmax`, tek füze (`double_shot=False`), geç uyarı savunması (`%80 MAW`), füzesi bitince kaçmaz (`abort_on_winchester=False`). |
| **`6_normal_dusman`** | `NormalPilot` | 2–5 | Sabırlı / baskıcı profilli, atış disiplinli normal düşman (`80 NM` kafa kafaya). |
| **`7_normal_dusman_genel`** | `NormalPilot` | 4 | 6. aşamanın kırmızısı (`40–90 NM`, rastgele yön/irtifa/hız); hedef sınavının kırmızısı. |
| **`8_self_play`** | `%70 ModelPilot` / `%30 NormalPilot` | 4 | %70 geçmiş dondurulmuş ajan modelleri (`7–8.` aşama havuzu) + %30 tam güç normal düşman çapa. |

Tablo, `run.py` `STAGES` listesindeki aktif 6 aşamadır.

## Kırmızının Pilot Dosyası (6, 7, 8. Aşama)

Aktif normal düşman pilotu `packages/bvr-pilots/pilotlar/pilot_v4.1.yaml` (köprü 4. aşama için `pilot_temel.yaml`) dosyasındadır:
- **Profil:** %50 baskıcı (`wez` doktrini, %60 baskıya devam) / %50 sabırlı (`dor`/`nez` doktrini, %40 baskıya devam).
- **Atış disiplini:** mavi sırtını döndüyse ve son füzeyle yalnızca gerçek isabet NEZ'i (`AIM120C_KILL_COLD`) içinde atar.

**Simülatörde tek uçuş (izlemek, oynamak):** sim'in kırmızısı varsayılan olarak `pilot_v4.1`'dir
(`packages/bvr-sim/simulator/pilots.yaml`).

```powershell
# Eğitilmiş modele karşı v4.1 kırmızı (kayıt görüntüleyicide açılır)
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --name deneme --controller blue=model:<zip> --controller red=pilot:pilot_v4.1

# Operatör olarak (mavi sensin) v4.1'e karşı uç: önce görüntüleyici kontrol kipinde, sonra sim
.venv\Scripts\python.exe BVR-Viewer\viewer.py --mode control
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --live --controller blue=operator --controller red=pilot:pilot_v4.1
```

**Eğitim ve sınav:** `6_normal_dusman` ve `7_normal_dusman_genel`'in `episode.yaml`'ında `enemy_pilot: pilot_v4.1` satırı
aynı dosyaya ayarlanır (8. aşamanın çapası da `pilot_v4.1`'dir). **Hedef sınavı da 7. aşamanın kırmızısını kullanır.**

---

## 2. Normal Düşman (`NormalPilot` — 6, 7, 8. Aşama)

### Manevra Öncelik Sırası (Her Tick, İlk Tutan Uygulanır)

| Sıra | Koşul | Manevra | Kural |
|---:|---|---|---|
| **1** | **Savun** (`is_defending`) | `Notch` / `Out` / `Drag` | Gelen füzenin uyarısı + gecikmesi dolunca başlar; füze **yenilene** (benden yavaş ve yaklaşmıyor) ya da bitene kadar sürer. |
| **2** | **Kendi Füzesi Bitti** (`Winchester`) | `Withdraw` (`0.45` gaz) | Rafta ve havada füzesi kalmadıysa art yakıcısız seyir gazıyla çekilir (mavi `0.50` MRT ile yetişebilir). Son füzesini NEZ'e sakladığı için mavi NEZ'e girmezse Winchester olmaz. |
| **3** | **Füze Destekle** | `Crank` (`%50` sol/sağ) | Havada pitbull olmamış füzesi varsa radar gimbal sınırında (`57°`) datalink'i sürer. |
| **4** | **Dönene Bas** (`|TA| > 90°`) | `Pursuit("pure")` | Mavi arkasını döndüyse MAR/pump yapmaz, kovalayıp mesafe kapatır. |
| **5** | **Dinamik MAR Kaçışı** *(histerezisli)* | `Out` | `menzil < mar_nm` olunca başlar; mesafe baş-başa **`DOR + 1 NM`** dışına çıkana kadar sürer (`OUT ↔ RECOMMIT` salınımını önler). **Mavi Winchester (4 füze bitmiş) veya soğuksa iptal olur — kırmızı dönüp vurur.** |
| **6** | **Pump** | `Pump` (`Drag` gibi) | Füze pitbull olduysa menzil açar (`%50` olasılıkla baskıya devam edilip atlanır). **Mavi Winchester ise yapılmaz.** |
| **7** | **Geri Dön** | `RecommitPursuit` | Savunma, MAR kaçışı veya pump sonrası `4 g` ile atış açısına (`|ATA| ≤ 31°`) döner, sonra `pure pursuit`. |
| **8** | **Yaklaş** | `Pursuit("pure")` | Varsayılan yaklaşma. |

### Atış Koşulları ve Doktrinler (`wez / dor / nez`)
- **Şartlar:** Savunmuyor + Winchester değil + datalink bekleyen füzesi yok (`double_shot=True`: pitbull sonrası 2. atış serbest) + `|ATA| ≤ 25°` + `10 s` salvo bekleme dolmuş + `can_fire` (WEZ & gimbal) + seçili doktrin menzilinde.
- **Atış disiplini** (`hold_fire_on_cold`, `reserve_last_missile`; yalnız 6, 7, 8. aşama ve hedef sınavı):
  - Mavi sırtını döndüyse (`|TA| > 90°`) yalnız mavinin **NEZ**'inin içindeyken atar: kaçan hedefe uzaktan atılan füze enerjisi bitip boşa gider.
  - **Son füzesini** yalnız NEZ içinde atar: füzelerini bitirip savunmasız kalmaz, sokulan maviye karşı tehdit olarak saklar.
- **Profil** (uçuş başında seçilir, uçuş boyunca sabit): atış doktrinlerini ve pitbull'da baskıya devam olasılığını belirler.

| Profil | Doktrinler | Pitbull'da baskıya devam | Eğitimde | Sınavda (24 uçuş) |
|---|---|---:|---:|---:|
| **Baskıcı** | `wez` (erken atar) | `%60` | `%50` | 8 |
| **Sabırlı** | `dor` / `nez` (yakını bekler) | `%40` | `%50` | 16 |

- **Her atıştan sonra profilin doktrinlerinden yeni doktrin seçilir.** Sınavda ilk atışın doktrini uçuş sırasıyla döner (wez / dor / nez), profil ondan çıkar; hedef sınavında doktrin `target_exam.yaml`'dan gelir (18 uçuşta 6 baskıcı / 12 sabırlı). Baskı oranları eski sabırlı / baskıcı kırmızıdan (v2), tasarım seçimi:

| Doktrin | Ne Zaman Atar | MAR Davranışı |
|---|---|---|
| **`wez`** | `0.65–0.85 × Rmax` (baskı atışı) | Dinamik MAR'da (`engagement.mar_nm`) döner |
| **`dor`** | Kendi `DOR`'una (`1.0 × dor_nm`) girince | Dinamik MAR'da döner |
| **`nez`** | Mavinin kaçamayacağı mesafenin `1.0–1.2 × NEZ` içine girince | Atana kadar MAR'ı yok sayar (risk alır) |

### Savunma Türü ve Uyarı Zamanlaması (`WarningDefense`)
- **Savunma manevrası** (bölüm başında ve savunmada değilken her yeni füze uyarısında yeniden çekilir):
  - **`%40` `Notch`** · **`%30` `Out`** · **`%30` `Drag`**
- **Savunmaya başlama anı** (her füze için ilk görüldüğünde sabitlenir; kırmızı TTI'yi bilmez, uyarıya tepki verir):

| Aşama | `MAW` (pitbull'da) | `MLW` (atışta) | `MLW` gecikme | `MAW` gecikme |
|---|---:|---:|---:|---:|
| `4_bvr_temel` | **`%80`** | `%20` | `0–5 s` | `2–6 s` |
| `6, 7, 8` | **`%60`** | `%40` | `0–5 s` | `0–4 s` |

- **Pump / Baskı (pitbull'da):** profile bağlı: baskıcı `%60`, sabırlı `%40` baskıya devam (`profiles`, `packages/bvr-pilots/pilotlar/pilot_v4.1.yaml`).
- **Mavi Winchester Kuralı:** Mavi 4 füzesini harcayıp havada füzesi kalmayınca kırmızı MAR kaçışı ve pump'ı kapatır, doğrudan dönüp maviyi avlar.

---

## 3. Karşılaştırma Pilotu (Baseline Mavi — `env/combat_env.py`)
Hedef sınavında (`target_exam.yaml`, 18 sabit uçuş) çıta olarak uçan sabit kurallı `NormalPilot`:
- Atış: `0.55 × Rmax`, `|ATA| ≤ 25°`, `double_shot = True`, `MAR = 12 NM`, `abort_on_winchester = True`.
- Savunma: her zaman `Notch`, `TTI ≤ 16 s`. Pitbull'da her zaman `Pump`.

---

## 4. Ajan Kırmızı Hakkında Ne Görür? (`env/observation.py`)
- Düşman uçağın konumu, hızı, yönü, TA/radar payı, WEZ, `NEZ / DOR / MAR / Rmax` oranları.
- Havadaki en tehlikeli 3 düşman füzesi (TTI sıralı) ve toplam atılan/ıskalayan düşman füze sayısı.
- **Görmedikleri:** Kırmızının rafta kaç füzesi kaldığı, bir sonraki doktrini, savunma türü veya uyarı gecikmesi.
