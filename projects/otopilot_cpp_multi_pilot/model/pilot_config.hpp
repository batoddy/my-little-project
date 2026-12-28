#pragma once

#include <string>
#include <vector>

#include "model/flight_command.hpp"

// Yaklaşma manevrası tarzı (Commit fazında)
enum class ApproachStyle
{
    Pure,       // Doğrudan hedefe burun (PurePursuit)
    Lead,       // Önleme açılı hızlı kapanma (LeadPursuit)
    Lag,        // Geriden takip (LagPursuit)
    Collision,  // Sabit kerteriz / PN kesişme (CollisionPursuit)
    Offset,     // Bearing'den sabit açı sapmalı yaklaşma (Offset)
    Flank,      // Düşmanın yan TA açısını tutarak yaklaşma (Flank)
};

// Atış menzili doktrini
enum class FirePolicy
{
    TrOffset,   // TR + fire_offset_nm (standart_skate, uzun_skate, flank_notcher, tuzak_kacan ilk atış)
    MsrPlus,    // MSR + fire_offset_nm (kisa_skate — daha yakın, yüksek Pk)
    NezPlus,    // max(enemy_nez + fire_offset_nm, MSR + 0.5) (banzai — çok yakın, öldürücü)
};

// Savunma manevrası tarzı (ColdDefend fazında)
enum class DefenseStyle
{
    OutDrag,        // Doğrudan Out (180°) → Drag
    NotchThenDrag,  // Önce Notch (90° beam, notch_max_s'ye kadar), tehdit sürüyorsa Out → Drag
};

// Bir pilot tipinin tüm uçuş zarfı, manevra ve karar parametreleri.
// Varsayılan değerler 100% geriye dönük uyumlu "legacy/3D standart" davranışa yakındır;
// preset_config(ad, is_2d_mode, seed, jitter_pct) ile 6 tanımlı pilottan biri oluşturulur.
struct PilotConfig
{
    std::string preset_name = "standart_skate";

    // --- Uçuş zarfı (2D ajan_v5 modu vs 3D tam mod) ---
    bool is_2d_mode = false;                     // true: max_throttle=0.50, max_g=4.0, out_descend_ft=0
    double max_throttle = throttle::MAX_THRUST;  // 0..1 üst sınır (2D'de 0.50 MRT)
    double max_g = 9.0;                          // g yapısal sınır (2D'de 4.0)
    double out_g = 6.0;                          // g Out/Drag/Recommit dönüş yükü (2D'de 4.0)
    double out_descend_ft = 3300.0;              // ft Out'ta alçalma miktarı (2D'de 0.0)
    double out_floor_ft = 10000.0;               // ft Out taban irtifası

    // --- Gaz planı (her zaman max_throttle ile kırpılır) ---
    double cruise_throttle = throttle::DEFAULT;  // Commit / Offset / Flank
    double crank_throttle = throttle::DEFAULT;   // Support / Crank
    double out_turn_throttle = throttle::MAX_THRUST;
    double out_run_throttle = throttle::MRT;
    double combat_throttle = throttle::MRT;      // Drag / Notch / Recommit / Chase

    // --- Yaklaşma geometrisi ---
    ApproachStyle approach = ApproachStyle::Pure;
    double approach_angle_deg = 0.0;             // Offset açısı (°) ya da Flank |TA| (°)
    double turn_to_fire_buffer_nm = 4.0;         // Offset/Flank: atış menziline bu kadar kala burun hedefe çevrilir
    int preferred_side = 0;                      // -1: Left, +1: Right, 0: otomatik / seed ile seçilir

    // --- Atış doktrini ---
    FirePolicy fire_policy = FirePolicy::TrOffset;
    double fire_offset_nm = 0.0;                 // TR / MSR / NEZ üzerine eklenen ofset (NM)
    double firing_ata_limit_deg = 25.0;          // Atış için azami |ATA| (°)
    double cold_shot_factor = 0.80;              // Saldırı R_cold çarpanı (savunma safety=1.1 hariç)
    double min_offensive_catch_nm = 0.5;         // Atış anında füzenin tahmini yetişme payı en az bu kadar (0-Pk koruması)
    bool double_shooting = false;                // İlk füze pitbull olunca düşman hot ise 2. füzeyi bas

    // --- Destek & Crank ---
    double crank_ata_deg = 57.0;                 // Hedef Crank |ATA| (°); gimbal-2° ile sınırlanır
    double s_crank_period_s = 0.0;               // > 0: her N saniyede Crank tarafını çevir (S-Crank)
    double dor_exit_offset_nm = 0.0;             // DOR çıkışına eklenen mesafe (uzun_skate: +2.0 NM)
    double mar_exit_margin_nm = 1.0;             // MAR destekli çıkışta MAR + bu pay
    double max_support_s = 0.0;                  // > 0: en fazla bu kadar destekle, sonra Pump Out (tuzak_kacan)
    double catch_shortfall_tol_nm = 0.5;         // Füze bu kadar eksik kalırsa destek bırakılır
    double late_pitbull_margin_s = 5.0;          // Çıkıştan sonra pitbull toleransı (s)
    double pitbull_tie_hysteresis_s = 2.5;       // Eşzamanlı atışta anlık DL kopmasını önleyen pay (s)

    // --- Trade & Savunma ---
    DefenseStyle defense_style = DefenseStyle::OutDrag;
    double notch_max_s = 0.0;                    // NotchThenDrag: en fazla bu kadar saniye Notch tut
    double notch_min_threat_range_nm = 6.5;      // Tehdit bu mesafenin içine girerse Notch bırakılıp Out→Drag yapılır
    double escape_safety_nm = 1.0;               // Kaçarken füzenin arkada bitme emniyet payı (NM; negatif = gizli ~2 NM yastığı daraltır)
    double min_fire_catch_margin_nm = 1.0;       // Trade'de atılacak füze düşman crank yapsa bile en az bu payla yetişmeli
    double fire_slack_min_s = 3.0;               // Trade'de pursuit → crank dönüş zaman payı (s)
    bool allow_early_trade_shot = true;          // Trade'de "son güvenli pencere" atışı izni
    double trade_fire_max_range_nm = 40.0;       // Trade'de erken karşı atış için üst menzil sınırı (banzai/kisa_skate 35 NM'den boşa atmasın)
    double snap_escape_safety_nm = -1.5;         // tuzak_kacan: Snapshot fazında daha cesur savunma payı
    double mar_defend_scale = 1.0;               // MAR kesintisi çarpanı (banzai: 0.72; kalıcı Abort değil Out/ColdDefend!)

    // --- Recommit & Kovalama (Chase) ---
    bool recommit_on_mrr_immediately = false;    // true: DRR beklemeden MRR'de hemen Recommit
    double drr_extra_nm = 0.0;                   // DRR üzerine ek açılma mesafesi (uzun_skate: +3.0 NM)
    double drr_wait_max_s = 40.0;                // Düşman hot iken DRR bekleme üst süresi (s)
    double recommit_fire_ata_deg = 30.0;         // Recommit bitiş |ATA| açısı (°)
    bool enable_chase = true;                    // Düşman cold olunca kovalama izni
    double chase_max_range_nm = 35.0;            // Bu mesafenin ötesinde kovalamayı bırak
    double chase_giveup_sep_kt = -120.0;         // Düşman bundan hızlı uzaklaşıyorsa ve menzil dışındaysa bırak

    // --- Tuzak / Pump-and-Snap (tuzak_kacan) ---
    bool snap_after_pump = false;                // İlk Pump→Recommit sonrası yakın Snapshot + tam destek moduna geç
    double snap_fire_offset_nm = 2.0;            // Snapshot fazında MSR + bu paydan atış
};

struct Aircraft;

namespace pilot_presets
{
    // Desteklenen 6 pilot tipinin adları:
    //   "standart_skate", "kisa_skate", "banzai", "uzun_skate", "flank_notcher", "tuzak_kacan"
    const std::vector<std::string>& names();
    std::string names_csv();

    // PilotConfig üretir; bilinmeyen ad gelirse std::invalid_argument fırlatır.
    //   is_2d_mode : true ise ajan_v5 2D fizik zarfı (max_thr=0.50, max_g=4.0, out_descend_ft=0) uygulanır.
    //   seed       : 0 değilse başlangıç tarafı (sol/sağ) ve jitter bu tohumla deterministik seçilir.
    //   jitter_pct : 0.0..0.25 arası; mesafe/süre eşiklerine ±jitter_pct rastgele çeşitlilik uygular.
    PilotConfig make(const std::string& preset_name,
                     bool is_2d_mode = true,
                     unsigned int seed = 0,
                     double jitter_pct = 0.0);

    // PilotConfig'teki zarf ve açı ayarlarını Aircraft.profile alanlarına yansıtır (max_g, out_g, crank_gimbal_offset, recommit_fire_ata).
    void apply_to_aircraft(Aircraft& aircraft, const PilotConfig& config);
}
