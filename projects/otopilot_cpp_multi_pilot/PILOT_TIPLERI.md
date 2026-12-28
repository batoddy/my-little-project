# `otopilot_cpp_multi_pilot` — Çoklu Pilot Tipleri ve Çekirdek Düzeltmeler Rehberi

Bu proje, orijinal `otopilot-cpp` projesine dokunmadan oluşturulmuş çoklu-pilot sürümüdür. Amacı:
1. `ajan_v5` (2D art yakıcısız / `4g` / sabit irtifa) ile **birebir uyumlu uçuş zarfında** (ve istenirse tek bayrakla tam 3D zarfta) çalışabilen,
2. Hesap ve FSM hataları giderilmiş,
3. Sadece atış mesafesiyle değil **yaklaşma manevrası, destek stili, savunma manevrası, çift atış ve geri dönüş doktriniyle** gerçekten ayrışan **6 farklı BVR pilot tipi** sunmaktır.

---

## 1. Orijinal `otopilot-cpp`'ye Göre Yapılan 6 Çekirdek Düzeltme

1. **İrtifa-Ölçekli Füze Uçuş Tablosu (`calculations/missile_geometry.cpp`):**
   - Orijinal `AIM120C_FLIGHT_TABLE` yalnızca `10 km (32.808 ft)` içindi; uçaklar `20k–10k ft`'e indiğinde füze ömrü `125 s`'den `82 s`'ye düştüğü hâlde `TR`, `catch_margin` ve tehdit hesabı hâlâ `10 km` tablosuna bakıyordu.
   - Artık `RmaxFit`'in irtifa eğrisiyle mesafe ve uçuş süresi ölçeklenir (`10 km`'de ölçek tam `1.000`, `20k ft`'te `~0.76`, `10k ft`'te `~0.44`).
2. **Saldırı vs. Savunma `R_cold` Ayrımı (`calculations/engagement.cpp`, `model/world.cpp`):**
   - Savunmada (`MAR`, `NEZ`, `DR`) `safety = 1.1` korunur (erken güvenli kaçış).
   - Saldırıda (`weapons.offensive_r_cold_nm`) `1.1` şişirmesi çıkarılıp pilotun `cold_shot_factor` çarpanı (`0.75–0.85`) uygulanır; kaçan hedefe 0-Pk ıska atışlar biter.
   - **`bvr-sim` 2D (`0.50` MRT) ölçüm doğrulaması:** Atış anı `583 kt` iken kaçan hedef `734 kt`'ye hızlanıyor; gerçek vuruş/ıska sınırı `10 km`'de **`13.5 NM` vurur / `14.0 NM` ıska** (`R / R_cold_raw(583kt) = 0.91`), `6 km`'de **`8.5 NM` vurur / `9.0 NM` ıska** (`0.88`). Eski `1.1×` (`16.35 / 10.6 NM`) `2–2.5 NM` ile garanti ıskalarken, **`0.80 × R_cold_raw`** (`11.9 / 7.7 NM`) her iki irtifada da güvenli vuruş bandındadır.
3. **`tr_nm()` Beam/Cold Düzeltmesi ve 0-Pk Koruması (`engagement.cpp`, `conditions.cpp`):**
   - Düşman `Beam/Cold` (`|TA| > 70°`) iken kapanma hızı artık yapay olarak `+320 kt` (`enemy_crank_closing_kt`) varsayılmaz; gerçek kapanma hızı ve asgari yetişme payı (`min_offensive_catch_nm`) kontrol edilir.
4. **Eşzamanlı Atışta Datalink Histerezisi (`decisions_fsm.cpp`):**
   - `Support_w_Threat` içinde `my_pitbull <= threat_pitbull + pitbull_tie_hysteresis_s (2.5 s)` eklenerek simetrik atışta `0.1 s` sonra anlık `COLD_DEFEND` / datalink kopması engellendi.
5. **MAR İhlalinde Kalıcı `Abort` Yerine `Out / ColdDefend` (`otopilot_fsm.cpp`):**
   - Orijinal kodda `MAR` içine giren uçak çıkışı olmayan `Abort` durumuna kilitlenip 4 füzeyle haritadan kaçıyordu. Artık `MAR` sınırında `Out` (tehdit varsa `ColdDefend`) yapar ve `MRR/DRR` dışına çıkınca tekrar `Recommit` edebilir.
6. **Tamamlanan Eksikler:**
   - `Weapons::active_missile()` çift atışta (2 füze havadayken) önce destek bekleyen (`!is_pitbull`) en yeni füzeyi takip eder.
   - `Chase` (`keep_chasing` ve `chase_or_let_go`) aktif edildi.
   - `2D / 3D` uçuş zarfı (`is_2d_mode`): `2D`'de tüm manevralar `max_throttle = 0.50` (art yakıcısız), `max_g = 4.0`, `out_descend_ft = 0` sınırına uyar; yakıt bitmez (`Mach 0.24` çöküşü olmaz). `3D` modunda AB + `6g` + `3300 ft Out` dalışı tek bayrakla geri açılır.

---

## 2. Altı Pilot Tipi (Detaylı Taktik Profil)

### 1) `standart_skate` — Dengeli F-16 BVR Doktrini *(Ana BC Öğretmeni + Temel Çapa)*
* **Yaklaşma:** `PurePursuit` (`0.45` gaz).
* **Atış:** `TR + 0.0 NM` (düşman `cold` ise `0.80 × R_cold`).
* **Destek:** `55° Crank`, `DOR` çıkışlı, tek atış (`double_shooting = false`).
* **Savunma & Dönüş:** `Out → Drag` (`escape_safety = 1.0 NM`), `DRR`'de `Recommit` (max `40 s` sonra `MRR`).
* **Kovalama:** Açık (`35 NM`'ye kadar).
* **Rolü:** Büyük hata yapmayan, tutarlı ve temiz F-16 BVR zaman çizelgesi; **Behavior Cloning (BC) için ana öğretmen**.

### 2) `kisa_skate` — Yüksek-Pk Avcı *(Yakın Destek + Çift Atış)*
* **Yaklaşma:** `CollisionPursuit` (PN kesişme, `0.50` tam askeri güç).
* **Atış:** `TR` yerine **`MSR + 2.0 NM`** bandına kadar basıp daha yakından yüksek `Pk` ile `MAR` destekli atar.
* **Destek:** `50° Crank`, `MAR + 1.5 NM`'ye kadar destek.
* **Çift Atış:** **Açık** — ilk füze `pitbull` olduğu anda düşman `hot` ise 2. füzeyi basar.
* **Savunma & Dönüş:** `escape_safety = 0.7 NM`, `Out → Drag`, `DRR` beklemeden **`MRR`'de anında `Recommit`**.
* **RL'ye Öğrettiği:** Yakın mesafe öldürücü atış ve kesintisiz çift-salvo baskısı altında hayatta kalma.

### 3) `banzai` — Agresif Baskıcı *(Launch & Decide)*
* **Yaklaşma:** `LeadPursuit` (`0.50` tam askeri güç).
* **Atış:** **`NEZ + 1.5 NM`** bandına kadar agresif basar; tehdit altında (`Trade`) hemen kaçmak yerine karşı atış arar.
* **Destek:** **Dar `38° Crank`** (`0.50` gaz) — desteklerken bile hızlı kapanmaya devam eder, `MAR + 0.5 NM`'ye kadar tutar.
* **Çift Atış & Kovalama:** **Açık** + agresif `Chase` (`42 NM`, `0.85 × R_cold`).
* **Savunma & Dönüş:** Çok cesur (`escape_safety = 0.3 NM`, `mar_defend_scale = 0.88`), son anda `Out → Drag`, `MRR`'de anında `Recommit`.
* **RL'ye Öğrettiği:** Zayıf savunmayı anında cezalandırır; ajan `banzai`'yi `MAR` içinde yakalayıp cezalandırmayı öğrenir.

### 4) `uzun_skate` — Temkinli Keskin Nişancı *(Launch & Leave)*
* **Yaklaşma:** **`Offset (28°)`** (uçuş başında sol/sağ seçili; atış bandına `3.5 NM` kala burnu çevirir).
* **Atış:** **`TR + 2.5 NM`** erken baskı atışı, tek atış (`double_shooting = false`).
* **Destek:** Geniş **`57° Crank`** (`0.40` gaz), **`DOR + 2.0 NM`** erken çıkış.
* **Savunma & Dönüş:** Çok temkinli (`escape_safety = 2.0 NM`), **`DRR + 3.0 NM`** geniş açılma, kovalama kapalı.
* **RL'ye Öğrettiği:** Uzun menzilli yem atışlarına paniklemeden, arayı kapatıp kaçak rakibi köşeye sıkıştırma.

### 5) `flank_notcher` — Yanal Geometrik Oyuncu *(Flank + S-Crank + 2 Kademeli Notch)*
* **Yaklaşma:** **`Flank (±40° TA)`** ile düşmanın yan açısına kayarak gelir (`4.5 NM` kala burun çevirir).
* **Atış & Destek:** `TR + 0.5 NM` atış, `52°` **S-Crank** (destek sırasında her **`13 s`**'de bir Crank tarafını tersine çevirerek füzenin enerjisini yanal saptırmayla tüketir).
* **Savunma (2 Kademeli):** `ColdDefend`'e girince tehdit `> 6.5 NM` ise **önce `Notch (90° Beam)`** (`max 10 s`) uygular. Tehdit `Notch` sırasında biterse `180°` sırt dönmeden hemen karşı saldırıya geçer; sürerse veya `< 6.5 NM` olursa `Out → Drag`'e düşer.
* **RL'ye Öğrettiği:** Düz kafa-kafaya ezberini bozar; yüksek `LOS rate` ve `Notch` savunmasına karşı çözüm üretme.

### 6) `tuzak_kacan` — Cold-Bait / Pump-and-Snap *(Kaçış Tuzağı & Ani Dönüş)*
* **Yaklaşma & 1. Faz (Pump):** **`Offset (32°)`** ile yaklaşır, `TR + 1.5 NM`'de tek yem füzesi atar, en fazla **`14 s`** destekleyip (`max_support_s`) bilerek **`Out` ("Pump")** yapar.
* **2. Faz (Snap Recommit):** Düşman peşinden `hot` gelirken tehdit bittiği anda **`MRR`'de ani `Recommit`** yapar ve **Snapshot modu** açılır (`PurePursuit`, **`MSR + 2.0 NM`** yakın atış, tam destek + çift atış!).
* **RL'ye Öğrettiği:** Körlemesine kovalayan ajanı `Recommit` anında gafil avlar; sabırlı mesafe/enerji yönetimini öğretir.

---

## 3. Parametre Karşılaştırma Tablosu (`model/pilot_config.cpp` — 2D Kalibre Edilmiş Final Değerler)

| Parametre | `standart_skate` | `kisa_skate` | `banzai` | `uzun_skate` | `flank_notcher` | `tuzak_kacan` |
|---|---|---|---|---|---|---|
| **Yaklaşma** | `Pure` | `Collision` | `Lead` | `Offset 28°` | `Flank 40°` | `Offset 32°` |
| **Atış Politikası** | `TR − 3.0` | `MSR + 0.5` | `NEZ + 5.0` | `TR + 0.5` | `TR − 3.5` | `TR − 1.0` → `Snap MSR − 1.5` |
| **Trade Üst Menzili** | `33.0 NM` | `29.0 NM` | `30.5 NM` | `38.0 NM` | `31.0 NM` | `33.0 NM` |
| **Crank Açısı** | `55°` | `50°` | `38°` | `57°` | `52°` (**S-Crank 12s**) | `55°` |
| **Destek Çıkışı** | `DOR` | `MAR + 0.0` | `MAR − 0.5` | `DOR + 1.5` | `DOR` | `max 14 s` (Pump) / Tam (Snap) |
| **Savunma** | `Out → Drag` | `Out → Drag` | `Out → Drag` | `Out → Drag` | **`Notch (12s) → Drag`** | `Out → Drag` |
| **`escape_safety_nm`** | `+0.5` | `−1.6` | `−2.0` | `+1.5` | `−1.2` | `+0.5` (Pump) / `−1.8` (Snap) |
| **Recommit** | `DRR` (`40s→MRR`) | `MRR` | `MRR` | `DRR + 3.0` | `DRR` (`30s→MRR`) | `MRR` (Snap) |
| **Çift Atış** | Hayır | **Evet** | **Evet** | Hayır | Hayır | Snap fazında **Evet** |
| **Kovalama (`Chase`)** | Evet (`35 NM`) | Evet (`38 NM`) | Evet (`42 NM`) | Hayır | Evet (`32 NM`) | Evet (`30 NM`) |

> **Not (`escape_safety_nm` negatif değerler):** `AIM120C_R_COLD` (`safety = 1.1`) ve `out_plan` hesabı kendi içinde `~2.0 NM` gizli emniyet yastığı taşır. Negatif `escape_safety_nm` (`−1.2`..`−2.0`) agresif/risk alan pilotlarda bu yastığı daraltarak onları gerçekten ölümcül menzile sokar.

---

## 4. Kullanım

### Derleme
```powershell
cmake -S . -B build -G "MinGW Makefiles"
cmake --build build -j
.\build\maneuver_test.exe
```

### TCP ile (`main.exe`)
```powershell
.\main.exe --list-presets
.\main.exe --aircraft blue --preset standart_skate --2d --seed 1 --jitter 0.05 127.0.0.1 6000
.\main.exe --aircraft red  --preset banzai         --2d --seed 2 --jitter 0.05 127.0.0.1 6000
```
*(3D tam zarf için `--3d` verilir.)*

### Tek Komutla Kayıtlı Maç & Turnuva (`python/`)
```powershell
# Tek kayıtlı maç (BVR-Viewer'da recordings/ altından açılır)
.\.venv\Scripts\python.exe projects\otopilot_cpp_multi_pilot\python\run_match.py --blue standart_skate --red banzai --altitude 6000 --range 50 --name deneme_6km

# 6'lı round-robin turnuva (istediğin irtifada)
.\.venv\Scripts\python.exe projects\otopilot_cpp_multi_pilot\python\run_tournament.py --matches-per-pair 1 --altitude 6000 --workers 6
```

### Süreç İçi Köprü (`otopilot_bridge.dll` / Python)
Eski `OTP_API_VERSION = 1` arayüzüyle %100 uyumludur; ek olarak:
* `otp_set_preset(handle, preset_name, is_2d_mode, seed, jitter_pct)`
* `otp_list_presets()`

Hazır Python adaptörü: `python/multi_pilot_controller.py` (`MultiPilotController`).

---

## 5. `ajan_v5` Eğitiminde Kullanım Kuralı
* **BC (Aşama 1 — Taklit):**
  * **Öğretmen (Mavi):** Tek bir tutarlı çekirdek pilot (`standart_skate`), **`jitter = 0.0`** ile deterministik uçurulur (böylece *mode averaging* olmaz; dağılım genişlemesi DART eylem gürültüsü ile verilir).
  * **Rakipler (Kırmızı):** **6 pilotun tamamı** (`seed` + `jitter = 0.08–0.10` ile) döner.
* **Self-Play & Sınav (Aşama 3 & Final):** **6 pilotun tamamı** (`jitter = 0.08` rakiplerde; final sınavında `jitter = 0.0` sabit tohumlarla) rakip havuzunda ve final karnesinde yer alır.
