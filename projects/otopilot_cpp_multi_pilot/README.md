# C++ otopilot

Değiştirme ve yapılandırma: [GELISTIRME.md](GELISTIRME.md)

`main.exe` uçak başına bir TCP istemcisidir: sim'e bağlanır, protokol v3'ü konuşur
(`hello` → `hello_ack` → her karar anında `state` / `command` → `end`) ve bir uçağı kurallı durum makinesiyle
(`OtopilotFSM`, [control/fsm/](control/fsm)) uçurur. Kod kuralları: [KOD_STANDARTLARI.md](KOD_STANDARTLARI.md).
Sözleşme: [packages/bvr-protocol](../../packages/bvr-protocol/README.md).
Aynı döngü süreç içinde de çalışır: `otopilot_bridge.dll` ([bridge/](bridge/otopilot_bridge.hpp)) ve Python adaptörü
[packages/otopilot-bridge](../../packages/otopilot-bridge/README.md); TCP ile birebir aynı kararı verir.

## Çalıştırma

```text
main.exe [--aircraft <id>] [IPv4] [port]      varsayılan: sim'in boşta bıraktığı ilk uçak, 127.0.0.1, 6000
```

Süreç tek uçak yönetir; düşman, `hello`'daki listede takımı farklı olan uçaktır. İki uçağı da C++ uçursun: iki süreç
aynı sime bağlanır (`--aircraft blue`, `--aircraft red`); sim'i başlatma komutu [GELISTIRME.md](GELISTIRME.md) §5'tedir.
Düşmanın FSM'i de hesap tutarlılığı için her adım çalışır, komutu gönderilmez.

**Operatör kontrolü:** protokol v3'te `main.cpp` bu kipi açmaz. Operatör sim tarafında bir Python kontrolcüsüdür:
`python packages/bvr-sim/simulator/main.py --live --controller red=operator` + `main.exe --aircraft blue`.
C++ tarafındaki `control/operator/` (`OperatorPilot`, `Sim::set_hostile_by_operator`) yerinde durur, `main.cpp` çağırmaz.

## Derleme

`build/` kuruluysa proje kökünden:

```bash
cmake --build projects/otopilot-cpp/build      # main.exe (proje klasörüne) ve build/maneuver_test.exe
projects/otopilot-cpp/build/maneuver_test.exe
```

İlk kurulum (MinGW kısa yolu, bayraklar), hedefler ve doğrulama: [GELISTIRME.md](GELISTIRME.md#derleme).

## Bir adım (`Sim::step`)

1. `StateReader` ölçümleri ve sim'in son uyguladığı komutu (`own.command`) okur.
2. `World::update` düşman atamasını, füze bilgilerini, her uçağın `picture` ve `weapons` hesaplarını yapar.
3. Önceki adımın atış emri sıfırlanır; her `OtopilotFSM::step` önce üst kurallara (`check_abort`, `check_threat`) bakar,
   sonra o durumun manevrasını uçurup kararına göre geçiş yapar.
4. `CommandWriter` yönetilen uçağın komutunu, atış emrini ve hesap kanallarını (`annotations`) yazar.

## Dizin haritası

```text
projects/otopilot-cpp/
├── main.cpp                               (komut satırı, bağlantı, state → command döngüsü)
├── bridge/otopilot_bridge.hpp / .cpp      (otopilot_bridge.dll: aynı döngünün C arayüzü; Python: packages/otopilot-bridge)
├── CMakeLists.txt                         (core kütüphanesi, main, otopilot_bridge, maneuver_test)
├── README.md / GELISTIRME.md / KOD_STANDARTLARI.md
├── control/
│   ├── sim.hpp / sim.cpp                  (adım sırası, iki OtopilotFSM)
│   ├── conditions.hpp / conditions.cpp    (isimli geçiş koşulları, Aspect bantları)
│   ├── fsm/
│   │   ├── otopilot_fsm.hpp / .cpp        (OtopilotFSM: durumlar ve geçişler)
│   │   ├── otopilot_state.hpp             (OtopilotState listesi)
│   │   ├── decisions_fsm.hpp / .cpp       (decide:: karar fonksiyonları)
│   │   ├── fsm_kararlar.txt               (karar akışı)
│   │   └── fsm_gecis_tablosu.txt / .html  (geçiş tablosu)
│   ├── maneuvers/                         (maneuver.hpp taban, maneuvers.hpp hepsi; beam, commit, crank, drag,
│   │                                       flank, fly_heading, hold, notch, offset, out, pursuit, recommit)
│   └── operator/                          (operator_order.hpp, operator_pilot.hpp / .cpp; main.cpp kullanmıyor)
├── model/
│   ├── aircraft.hpp                       (uçak: ölçüm, picture, weapons, command, phase, state)
│   ├── world.hpp / world.cpp              (World::update: hesap sırası)
│   ├── picture.hpp                        (atanmış düşmana göre geometri ve kaçış)
│   ├── weapons.hpp / weapons.cpp          (füze slotları, atış, WEZ/NEZ/F-pole)
│   ├── kinematics.hpp, missile.hpp, flight_command.hpp, phase.hpp, turn_result.hpp
│   └── profiles/                          (aircraft_profiles.hpp, missile_profiles.hpp, missile_flight_table.hpp)
├── calculations/
│   ├── geometry.hpp / .cpp                (mesafe, bearing, ATA, TA, LOS, kapanma)
│   ├── turn.hpp / .cpp                    (dönüş süresi, yarıçapı, yer değişimi)
│   ├── engagement.hpp / .cpp              (WEZ, A/F-pole, TR, out planı, R_cold, NEZ, MAR, MRR, DR, DOR)
│   ├── missile_geometry.hpp / .cpp        (füzenin kendi hedefine göre hesapları)
│   ├── threats.hpp / .cpp                 (bana gelen füzeler, tehlike sırası)
│   └── trade.hpp / .cpp                   (TRADE hesapları)
├── io/
│   ├── connection.hpp / .cpp              (Winsock TCP, satır çerçeveleme)
│   ├── messages.hpp / .cpp                (Message, JSON kodlama)
│   ├── state_reader.hpp / .cpp            (hello/state → World; m → ft, m/s → kt)
│   ├── command_writer.hpp / .cpp          (hello_ack ve command)
│   ├── calculation_writer.hpp / .cpp      (hesap kanalları: annotations)
│   └── console_log.hpp / .cpp, roles.hpp
├── common/                                (units.hpp, angles.hpp, ned.hpp, formulas.hpp)
├── tests/maneuver_test.cpp
├── olcumler/                              (profil katsayılarının ölçümleri: wez/, r_cold/, faz4_olcum/,
│                                           fuze_analiz/, fuze_ucus_tablosu.md)
└── third_party/nlohmann/                  (JSON)
```

## Hangi dosyaya gidilir?

| İş | Kaynak |
|---|---|
| Durumlar ve geçişler | [control/fsm/otopilot_fsm.cpp](control/fsm/otopilot_fsm.cpp) |
| Karar kuralları (atış, destek, trade, savunma, recommit) | [control/fsm/decisions_fsm.cpp](control/fsm/decisions_fsm.cpp), akış [fsm_kararlar.txt](control/fsm/fsm_kararlar.txt) |
| Geçiş koşulları | [control/conditions.cpp](control/conditions.cpp) |
| Adımın okuma–hesap–karar–yazma sırası | [control/sim.cpp](control/sim.cpp) |
| Manevraların komut üretmesi ve bitişi | [control/maneuvers/](control/maneuvers) |
| Hesaplanan durum: geometri, kaçış, tehdit | [model/picture.hpp](model/picture.hpp) |
| Füze slotları, atış, kendi WEZ/NEZ/F-pole | [model/weapons.hpp](model/weapons.hpp) |
| Hesapları ilgili uçak/füze alanlarına koymak | [model/world.cpp](model/world.cpp) |
| Uçak sabitleri (`main_weapon`, g, radar, `out_g`) | [model/profiles/aircraft_profiles.hpp](model/profiles/aircraft_profiles.hpp) |
| Füze menzil, pitbull, patlama yarıçapı, R_cold, Rmax (WEZ) | [model/profiles/missile_profiles.hpp](model/profiles/missile_profiles.hpp) |
| Geometri, dönüş, angajman, tehdit hesapları | [calculations/](calculations) |
| JSON ölçümünü C++ nesnelerine okumak | [io/state_reader.cpp](io/state_reader.cpp) |
| Uçuş ve atış komutunu JSON'a çevirmek | [io/command_writer.cpp](io/command_writer.cpp) |
| Hesabı kayda ve görüntüleyiciye çıkarmak | [io/calculation_writer.cpp](io/calculation_writer.cpp) |

Uçak profilindeki `main_weapon` WEZ, NEZ, F-pole ve karşı tarafın R_cold/MAR hesabında kullanılır. Füze slotları
`hello`'dan kurulur: her slotun `designation`'ı `missile_profile()` tablosundan profil seçer, tabloda yoksa hata.
Profil değeri sim'deki füzenin fizik/güdüm modelini değiştirmez.

## Birimler

| Büyüklük | C++ birimi / alan örneği |
|---|---|
| İrtifa | ft — `altitude_ft` |
| Mesafe ve menzil | NM — `range_3d_nm`, `mar_nm` |
| Hız ve kapanma | kt — `tas_kt`, `closure_kt` |
| Zaman / açı | saniye / derece — `_s`, `_deg` |

`tas_kt` gerçek hava hızıdır (KTAS). LOS vektörü (`los_nm`) NM, NED hız vektörü kt'dir; `los_unit`, Mach ve yük
faktörü birimsizdir. Patlama yarıçapı ft'tir (`blast_radius_ft`). Sim metre ve m/s kullanır: `StateReader` C++
birimlerine, `CommandWriter` irtifa hedefini metreye (`altitude_m`) çevirir. NM / kt saat verdiği için saniye hesaplarında
`SECONDS_PER_HOUR` gerekir; dönüş yarıçapı metredir (`turn::radius_m`), yer değişimi NM'dir (`turn::displacement_nm`).
Dönüşümler: `common/units.hpp`.

## Kod örnekleri

### Ölçüm ve hesaplara erişim

```cpp
own.kinematics.heading_deg     // ölçülen burun yönü, ±180
own.kinematics.altitude_ft     // ft
own.kinematics.tas_kt          // KTAS
own.picture.range_3d_nm        // atanmış düşmana mesafe, NM
own.picture.ata_deg            // + sağımda, - solumda
own.picture.ta_deg             // düşmanın burnu bana göre; 0 hot, 180 cold
own.picture.mar_nm             // Minimum Abort Range, NM
own.picture.threat             // const Missile*: en tehlikeli gelen füze; yoksa nullptr
own.picture.threats            // bütün gelen füzeler, en tehlikeliden sıralı

own.weapons.wez                // benim WEZ'im (profile.main_weapon'a göre)
own.weapons.enemy_in_wez       // düşman WEZ'imde mi
own.weapons.enemy_in_nez       // düşman NEZ'imde mi
own.weapons.f_pole_nm          // std::optional<double>: çözüm yoksa değer yok
```

`picture` atanmış düşmana göre geometri ve **kaçış**, `weapons` **benim füzem**dir. Hesaplanan alanlar yalnız okunur;
yeni değer `calculations/`'a fonksiyon, `picture.hpp`/`weapons.hpp`'ye alan olarak eklenir ve `World::update`'te doldurulur.

```cpp
if (const auto f_pole_nm = own.weapons.f_pole_nm)   // değer varsa
{
    if (*f_pole_nm > 15.0) { ... }
}
if (own.picture.threat != nullptr) { ... }           // tehdit adrestir, optional değil
```

### Yön, irtifa ve gaz hedefi

```cpp
own.command.set_heading_deg(own.picture.bearing_deg + 30.0)
           .set_altitude_ft(26000.0)
           .set_throttle(throttle::MRT)
           .set_g_limit(4.0, own.profile.max_g);
```

`FlightCommand` ulaşılmak istenen hedeftir. Setter'lar yönü ±180'e sarar, gazı 0..1'e sıkıştırır, g sınırını
`max_g`'ye indirir. Gaz seviyeleri (`model/flight_command.hpp`): `throttle::IDLE` (0.1), `CRANK` (0.40), `DEFAULT` (0.45),
`MRT` (0.5, askeri güç), `MAX_THRUST` (1.0, tam art yakıcı). Her adım `own.command` sim'in son uyguladığı komutla başlar;
yazılan değer başkası yazılana kadar kalır. g sınırı sim'den okunmaz: her adım yok başlar, gerekiyorsa manevra koyar.

### Durum geçişi

```cpp
// control/fsm/otopilot_fsm.cpp
void OtopilotFSM::step_support(Aircraft& own)
{
    maneuvers_.fly(own, maneuvers_.crank);
    const Decision<SupportAction> decision = decide::when_to_stop_support(own, support_exit_);
    switch (decision.choice)
    {
    case SupportAction::KeepSupporting:
        record_keep(own, " SUPPORT: DESTEĞE DEVAM", decision.reason);
        break;
    case SupportAction::Out:
        go_to(own, OtopilotState::Out, " SUPPORT -> OUT", decision.reason);
        break;
    ...
    }
}
```

Durum yalnız `go_to` ile değişir; `go_to(own, durum, metin, neden)` kararı `own.decision`'a yazar. Yeni karar: seçimi
`decisions_fsm.hpp`'deki enum'a, kuralı `decisions_fsm.cpp`'deki `decide::` fonksiyonuna, geçişi ilgili `step_*`'a ekle.

`Maneuvers::fly` fazı manevradan alır ve komutu yazar. Manevra değişince `enter()` bir kez çalışır (ilk `fly()` dahil);
aynı manevrayı kullanan iki durum arasındaki geçiş yeniden giriş sayılmaz.

### Koşullar

İsimli, saf sorgular `control/conditions.hpp`'dedir (`condition::` ad alanı) ve yalnız `own`'u okur: `in_mar`, `in_dor`,
`enemy_in_my_wez`, `enemy_in_my_r_cold`, `beyond_mrr`, `enemy_cold`, `enemy_hot`, `has_live_missile`, `has_alive_threat`,
`has_active_threat`, `supporting` ve diğerleri.

`enemy_aspect(own)` düşmanın burnunu (`picture.ta_deg`), `my_aspect(own)` benim burnumu (`picture.ata_deg`) `Aspect`
olarak verir: `Hot` (≤ 30°), `Flank` (≤ 70°), `Beam` (≤ 110°), `Cold` (ötesi); sağ/sol ayrılmaz.

```cpp
if (condition::enemy_aspect(own) == Aspect::Cold) { ... }   // düşman benden uzaklaşıyor
```

### Manevralar

| Manevra | Faz | Gaz | g sınırı | Durumu |
|---|---|---|---|---|
| `hold` | Hold | DEFAULT | 4 | girişte yön/irtifayı kilitler; ±2° ve ±100 ft içinde `Satisfied` |
| `out` | Out | dönüşte ve düşman yaklaşırken MAX_THRUST, dönüş bitince MRT | `out_g` | \|ATA\| > 177° → `Done` |
| `commit` | Commit | DEFAULT | 4 | burun hedefe ±2° içindeyse `Satisfied` |
| `recommit` | Recommit | MAX_THRUST | `out_g` | \|ATA\| ≤ `recommit_fire_ata_deg` + 1° → `Done` |
| `crank` | Crank | DEFAULT | 3 | hedef ATA'ya ±2° yakın ve radar içindeyse `Satisfied`; taraf girişte TA'ya göre seçilir, TA 10° karşıya geçince değişir |
| `beam` | Beam | DEFAULT | 4 | seçilen tarafta ATA ±90°'ye ±2° içinde `Satisfied` |
| `flank` | Flank | DEFAULT | 4 | `set(target_ta_deg, tolerance_deg = 3)`; TA tolerans içindeyse `Satisfied` |
| `drag` | Drag | MRT | `out_g` | tehdit 6 hizasında (±2°) `Satisfied` |
| `notch` | Notch | DEFAULT | 4 | tehdit 3 ya da 9 hizasında (±2°) `Satisfied` |
| `offset` | Offset | DEFAULT | 4 | `set(offset_deg, side)`; hedef ATA'ya ±2° içinde `Satisfied` |
| `fly_heading` | FlyHeading | DEFAULT | 4 | `set(heading_deg)`; ±2° içinde `Satisfied` |
| `pursuit` | Pure/Lag/LeadPursuit, Collision | `set(mode, throttle)`, varsayılan DEFAULT | 4 | Pure/Lag/Lead: hedef yöne ±2° içinde `Satisfied`; Collision: kapanma pozitif ve LOS hızı ±0,1°/s içindeyse |

`Running`: koşul henüz sağlanmıyor; `Satisfied`: şu anda sağlanıyor, manevra sürer (kalıcı bayrak değildir);
`Done`: bitiş koşulu oluştu. `status()` ve `is_satisfied()` komut üretmez, geçiş yapmaz.

```cpp
maneuvers_.flank.set(40.0);      // düşmanın burnunun 40° sağı; -40.0 soludur, varsayılan tolerans ±3°
maneuvers_.fly(own, maneuvers_.flank);
if (maneuvers_.flank.is_satisfied(own)) { ... }
if (maneuvers_.out.status(own) == ManeuverStatus::Done) { ... }   // düşman arkamda

maneuvers_.offset.set(40.0, ManeuverSide::Right);   // bearing'in 40° sağı
maneuvers_.fly(own, maneuvers_.offset);
```

Flank, yatay menzilde hedefin istenen yanına takip noktası koyar (tepki süresi 20 s); hız eşleme ve hedef dönüşünü öngörme
yoktur. Pursuit'te Lag LOS hareketinin 15° gerisine, Lead 20° önüne sabit sapma kullanır; Collision LOS hızıyla orantılı
düzeltme ekler. Pursuit yalnız yatay geometriye bakar.

### Atış ve füzeler

```cpp
if (own.weapons.fire()) { ... }                              // bu adım için atış emri oluştu
const Missile* supporting = own.weapons.active_missile();    // en son atılan aktif füzem; yoksa nullptr
for (const Missile* missile : own.weapons.active_missiles()) { ... }   // atış sırasıyla
if (supporting != nullptr && supporting->target.is_pitbull) { ... }
if (const Missile* threat = own.picture.threat)
{
    // threat->target.range_nm, threat->target.is_pitbull, threat->kinematics.mach
}
int remaining = own.weapons.missiles_left();
```

`fire()` isabet ya da sim onayı değildir; hazır füze yoksa ya da bu adım zaten emir verildiyse `false` döner. Slotu sim seçer
(ilk hazır füze). Füze işaretçileri sonraki adıma saklanmaz.

### Yeni manevra

`control/maneuvers/` altına `.hpp/.cpp` aç, `Maneuver`'dan türet (`phase()`, `update()`; gerekiyorsa `enter()`, `status()`),
`maneuvers.hpp`'ye include ve `Maneuvers` üyesi ekle, bir durumda `maneuvers_.fly(own, maneuvers_.yeni)` ile uçur.

```cpp
class RightOffset : public Maneuver
{
public:
    Phase phase() const override { return Phase::Offset; }
    FlightCommand update(const Aircraft& own) override;   // command = own.command; set_heading_deg(bearing + 30) ...
};
```

Yeni `Phase` değeri dış sözleşmedir: `model/phase.hpp` ile görüntüleyicideki `PHASE_NAMES` listesi birlikte güncellenir.
