#include "model/pilot_config.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "model/aircraft.hpp"

namespace
{
    void apply_2d_envelope(PilotConfig& cfg)
    {
        cfg.is_2d_mode = true;
        cfg.max_throttle = throttle::MRT;       // 0.50 — art yakıcısız
        cfg.max_g = 4.0;                        // ajan_v5 max 4g
        cfg.out_g = 4.0;
        cfg.out_descend_ft = 0.0;               // sabit irtifa
        cfg.cruise_throttle = std::min(cfg.cruise_throttle, throttle::MRT);
        cfg.crank_throttle = std::min(cfg.crank_throttle, throttle::MRT);
        cfg.out_turn_throttle = throttle::MRT;
        cfg.out_run_throttle = throttle::MRT;
        cfg.combat_throttle = throttle::MRT;
    }

    void apply_3d_envelope(PilotConfig& cfg)
    {
        cfg.is_2d_mode = false;
        cfg.max_throttle = throttle::MAX_THRUST;
        cfg.max_g = 9.0;
        cfg.out_g = 6.0;
        cfg.out_descend_ft = 3300.0;
        cfg.out_turn_throttle = throttle::MAX_THRUST;
        cfg.out_run_throttle = throttle::MRT;
        cfg.combat_throttle = throttle::MAX_THRUST;
    }

    double jittered(double value, double jitter_pct, std::mt19937& rng)
    {
        if (jitter_pct <= 0.0 || value == 0.0)
        {
            return value;
        }
        std::uniform_real_distribution<double> dist(1.0 - jitter_pct, 1.0 + jitter_pct);
        return value * dist(rng);
    }
}

const std::vector<std::string>& pilot_presets::names()
{
    static const std::vector<std::string> kNames = {
        "standart_skate",
        "kisa_skate",
        "banzai",
        "uzun_skate",
        "flank_notcher",
        "tuzak_kacan",
    };
    return kNames;
}

std::string pilot_presets::names_csv()
{
    std::string out;
    const auto& list = names();
    for (std::size_t i = 0; i < list.size(); ++i)
    {
        if (i > 0)
        {
            out += ",";
        }
        out += list[i];
    }
    return out;
}

PilotConfig pilot_presets::make(const std::string& preset_name,
                                bool is_2d_mode,
                                unsigned int seed,
                                double jitter_pct)
{
    PilotConfig cfg;
    cfg.preset_name = preset_name;

    if (preset_name == "standart_skate")
    {
        // 1. Dengeli F-16 BVR doktrini (Ana BC öğretmeni + temel çapa)
        cfg.cruise_throttle = throttle::DEFAULT;
        cfg.crank_throttle = throttle::DEFAULT;
        cfg.combat_throttle = throttle::MRT;
        cfg.approach = ApproachStyle::Pure;
        cfg.fire_policy = FirePolicy::TrOffset;
        cfg.fire_offset_nm = -3.0;     // 4g 2D'de ~28-30 NM dengeli Skate atisi
        cfg.cold_shot_factor = 0.80;
        cfg.double_shooting = false;
        cfg.crank_ata_deg = 55.0;
        cfg.s_crank_period_s = 0.0;
        cfg.dor_exit_offset_nm = 0.0;
        cfg.mar_exit_margin_nm = 1.0;
        cfg.max_support_s = 0.0;
        cfg.defense_style = DefenseStyle::OutDrag;
        cfg.escape_safety_nm = 0.5;
        cfg.allow_early_trade_shot = true;
        cfg.trade_fire_max_range_nm = 33.0;
        cfg.mar_defend_scale = 0.92;
        cfg.recommit_on_mrr_immediately = false;
        cfg.drr_extra_nm = 0.0;
        cfg.drr_wait_max_s = 40.0;
        cfg.enable_chase = true;
        cfg.chase_max_range_nm = 35.0;
    }
    else if (preset_name == "kisa_skate")
    {
        // 2. Yüksek-Pk Avcı (Yakın destek + çift atış + MRR'de hızlı recommit)
        cfg.cruise_throttle = throttle::MRT;
        cfg.crank_throttle = throttle::MRT;
        cfg.combat_throttle = throttle::MRT;
        cfg.approach = ApproachStyle::Collision;
        cfg.fire_policy = FirePolicy::MsrPlus;
        cfg.fire_offset_nm = 0.5;      // MSR + 0.5 NM (~25-26 NM yüksek Pk)
        cfg.cold_shot_factor = 0.82;
        cfg.double_shooting = true;
        cfg.crank_ata_deg = 50.0;
        cfg.s_crank_period_s = 0.0;
        cfg.dor_exit_offset_nm = 0.0;
        cfg.mar_exit_margin_nm = 0.0;
        cfg.max_support_s = 0.0;
        cfg.defense_style = DefenseStyle::OutDrag;
        cfg.escape_safety_nm = -1.6;
        cfg.allow_early_trade_shot = true;
        cfg.trade_fire_max_range_nm = 29.0;
        cfg.mar_defend_scale = 0.82;
        cfg.recommit_on_mrr_immediately = true;
        cfg.drr_wait_max_s = 0.0;
        cfg.enable_chase = true;
        cfg.chase_max_range_nm = 38.0;
    }
    else if (preset_name == "banzai")
    {
        // 3. Agresif Baskıcı (Launch & Decide: Lead + NEZ atışı + dar 38° Crank + çift atış)
        cfg.cruise_throttle = throttle::MRT;
        cfg.crank_throttle = throttle::MRT;
        cfg.combat_throttle = throttle::MRT;
        cfg.approach = ApproachStyle::Lead;
        cfg.fire_policy = FirePolicy::NezPlus;
        cfg.fire_offset_nm = 5.0;      // NEZ + 5.0 NM (~25-26 NM yüksek Pk yakın atış)
        cfg.cold_shot_factor = 0.85;
        cfg.double_shooting = true;
        cfg.crank_ata_deg = 38.0;
        cfg.s_crank_period_s = 0.0;
        cfg.dor_exit_offset_nm = 0.0;
        cfg.mar_exit_margin_nm = -0.5;
        cfg.max_support_s = 0.0;
        cfg.defense_style = DefenseStyle::OutDrag;
        cfg.escape_safety_nm = -2.0;   // Gerçek Banzai: risk alır, ateş edip basar!
        cfg.fire_slack_min_s = 1.0;
        cfg.allow_early_trade_shot = true;
        cfg.trade_fire_max_range_nm = 30.5;
        cfg.mar_defend_scale = 0.78;
        cfg.recommit_on_mrr_immediately = true;
        cfg.drr_wait_max_s = 0.0;
        cfg.enable_chase = true;
        cfg.chase_max_range_nm = 42.0;
    }
    else if (preset_name == "uzun_skate")
    {
        // 4. Temkinli Keskin Nişancı (Launch & Leave: Offset 28° + erken atış + erken DOR çıkışı)
        cfg.cruise_throttle = throttle::DEFAULT;
        cfg.crank_throttle = throttle::CRANK;
        cfg.combat_throttle = throttle::MRT;
        cfg.approach = ApproachStyle::Offset;
        cfg.approach_angle_deg = 28.0;
        cfg.turn_to_fire_buffer_nm = 3.5;
        cfg.fire_policy = FirePolicy::TrOffset;
        cfg.fire_offset_nm = 0.5;      // TR + 0.5 NM (~33-34 NM erken baski atisi)
        cfg.cold_shot_factor = 0.75;
        cfg.double_shooting = false;
        cfg.crank_ata_deg = 57.0;
        cfg.s_crank_period_s = 0.0;
        cfg.dor_exit_offset_nm = 1.5;
        cfg.mar_exit_margin_nm = 1.5;
        cfg.max_support_s = 0.0;
        cfg.defense_style = DefenseStyle::OutDrag;
        cfg.escape_safety_nm = 1.5;
        cfg.allow_early_trade_shot = true;
        cfg.trade_fire_max_range_nm = 38.0;
        cfg.mar_defend_scale = 1.02;
        cfg.recommit_on_mrr_immediately = false;
        cfg.drr_extra_nm = 3.0;
        cfg.drr_wait_max_s = 50.0;
        cfg.enable_chase = false;
        cfg.chase_max_range_nm = 22.0;
    }
    else if (preset_name == "flank_notcher")
    {
        // 5. Yanal Geometrik Oyuncu (Flank 40° TA + S-Crank + 2 kademeli Notch → Drag)
        cfg.cruise_throttle = throttle::DEFAULT;
        cfg.crank_throttle = throttle::DEFAULT;
        cfg.combat_throttle = throttle::MRT;
        cfg.approach = ApproachStyle::Flank;
        cfg.approach_angle_deg = 40.0;
        cfg.turn_to_fire_buffer_nm = 4.5;
        cfg.fire_policy = FirePolicy::TrOffset;
        cfg.fire_offset_nm = -3.5;     // ~28 NM yan aci atisi
        cfg.cold_shot_factor = 0.80;
        cfg.double_shooting = false;
        cfg.crank_ata_deg = 52.0;
        cfg.s_crank_period_s = 12.0;
        cfg.dor_exit_offset_nm = 0.0;
        cfg.mar_exit_margin_nm = 0.8;
        cfg.max_support_s = 0.0;
        cfg.defense_style = DefenseStyle::NotchThenDrag;
        cfg.notch_max_s = 12.0;
        cfg.notch_min_threat_range_nm = 4.5;
        cfg.escape_safety_nm = -1.2;
        cfg.allow_early_trade_shot = true;
        cfg.trade_fire_max_range_nm = 31.0;
        cfg.mar_defend_scale = 0.86;
        cfg.recommit_on_mrr_immediately = false;
        cfg.drr_extra_nm = 0.0;
        cfg.drr_wait_max_s = 30.0;
        cfg.enable_chase = true;
        cfg.chase_max_range_nm = 32.0;
    }
    else if (preset_name == "tuzak_kacan")
    {
        // 6. Cold-Bait / Pump-and-Snap (Offset 32° + kısa destek Pump Out → MRR'de ani Snap Recommit)
        cfg.cruise_throttle = throttle::DEFAULT;
        cfg.crank_throttle = throttle::DEFAULT;
        cfg.combat_throttle = throttle::MRT;
        cfg.approach = ApproachStyle::Offset;
        cfg.approach_angle_deg = 32.0;
        cfg.turn_to_fire_buffer_nm = 3.5;
        cfg.fire_policy = FirePolicy::TrOffset;
        cfg.fire_offset_nm = -1.0;     // ~30 NM ilk yem atisi → 14s Pump → MRR'de yakin Snap
        cfg.cold_shot_factor = 0.80;
        cfg.double_shooting = false;
        cfg.crank_ata_deg = 55.0;
        cfg.s_crank_period_s = 0.0;
        cfg.dor_exit_offset_nm = 0.0;
        cfg.mar_exit_margin_nm = 0.5;
        cfg.max_support_s = 14.0;
        cfg.defense_style = DefenseStyle::OutDrag;
        cfg.escape_safety_nm = 0.5;
        cfg.snap_escape_safety_nm = -1.8;
        cfg.allow_early_trade_shot = true;
        cfg.trade_fire_max_range_nm = 33.0;
        cfg.mar_defend_scale = 0.88;
        cfg.recommit_on_mrr_immediately = true;
        cfg.drr_wait_max_s = 0.0;
        cfg.enable_chase = true;
        cfg.chase_max_range_nm = 30.0;
        cfg.snap_after_pump = true;
        cfg.snap_fire_offset_nm = -1.5;   // Snapshot: MSR - 1.5 NM (~23-24 NM) yakin tuzak atisi!
    }
    else
    {
        throw std::invalid_argument("Bilinmeyen pilot tipi: '" + preset_name + "'. Gecerli tipler: " + names_csv());
    }

    if (is_2d_mode)
    {
        apply_2d_envelope(cfg);
    }
    else
    {
        apply_3d_envelope(cfg);
    }

    const double clamped_jitter = std::clamp(jitter_pct, 0.0, 0.25);
    if (seed != 0)
    {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> side_dist(0, 1);
        cfg.preferred_side = (side_dist(rng) == 0) ? -1 : 1;

        if (clamped_jitter > 0.0)
        {
            cfg.fire_offset_nm = jittered(cfg.fire_offset_nm, clamped_jitter, rng);
            cfg.escape_safety_nm = jittered(cfg.escape_safety_nm, clamped_jitter, rng);
            cfg.drr_wait_max_s = jittered(cfg.drr_wait_max_s, clamped_jitter, rng);
            cfg.approach_angle_deg = std::clamp(jittered(cfg.approach_angle_deg, clamped_jitter, rng), 0.0, 75.0);
            cfg.notch_max_s = jittered(cfg.notch_max_s, clamped_jitter, rng);
            cfg.s_crank_period_s = jittered(cfg.s_crank_period_s, clamped_jitter, rng);
            cfg.max_support_s = jittered(cfg.max_support_s, clamped_jitter, rng);
        }
    }
    else
    {
        cfg.preferred_side = 1;   // Deterministik varsayılan: sağ
    }

    return cfg;
}

void pilot_presets::apply_to_aircraft(Aircraft& aircraft, const PilotConfig& config)
{
    aircraft.config = config;
    aircraft.profile.max_g = std::min(aircraft.profile.max_g, config.max_g);
    aircraft.profile.out_g = std::min(config.out_g, aircraft.profile.max_g);
    const double safe_crank_ata = std::clamp(config.crank_ata_deg, 15.0, std::max(15.0, aircraft.profile.radar_gimbal_deg - 2.0));
    aircraft.profile.crank_gimbal_offset_deg = aircraft.profile.radar_gimbal_deg - safe_crank_ata;
    aircraft.profile.recommit_fire_ata_deg = config.recommit_fire_ata_deg;
}
