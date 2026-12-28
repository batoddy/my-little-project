#include "control/conditions.hpp"

#include <algorithm>
#include <cmath>

#include "calculations/missile_geometry.hpp"
#include "common/units.hpp"
#include "model/missile.hpp"

namespace
{
    constexpr double HOT_MAX_DEG = 30.0;     // derece, bu açıya kadar hot
    constexpr double FLANK_MAX_DEG = 70.0;   // derece, bu açıya kadar flank
    constexpr double BEAM_MAX_DEG = 110.0;   // derece, bu açıya kadar beam; ötesi cold

    Aspect aspect_of(double angle_deg)   // açıyı (±180) sınıfa çevirir; yön değil büyüklük
    {
        const double size_deg = std::abs(angle_deg);

        Aspect aspect = Aspect::Cold;
        if (size_deg <= HOT_MAX_DEG)
        {
            aspect = Aspect::Hot;
        }
        else if (size_deg <= FLANK_MAX_DEG)
        {
            aspect = Aspect::Flank;
        }
        else if (size_deg <= BEAM_MAX_DEG)
        {
            aspect = Aspect::Beam;
        }
        return aspect;
    }

    bool has_viable_shot_catch_margin(const Aircraft& own)
    {
        const double enemy_closing_kt = condition::enemy_hot(own)
            ? std::max(own.picture.enemy_closure_kt, own.picture.enemy_crank_closing_kt)
            : own.picture.enemy_closure_kt;
        const double margin_nm = missile_geometry::catch_margin_nm(
            own.profile.main_weapon, 0.0, own.picture.range_3d_nm, enemy_closing_kt, own.kinematics.altitude_ft);
        return (margin_nm >= own.config.min_offensive_catch_nm);
    }
}

bool condition::in_mar(const Aircraft& own)
{
    return own.picture.is_in_mar;
}

bool condition::in_dor(const Aircraft& own)
{
    return own.picture.is_in_dor;
}

bool condition::enemy_in_my_wez(const Aircraft& own)
{
    return own.weapons.enemy_in_wez;
}

bool condition::enemy_in_my_tr_plus(const Aircraft& own, double extra_nm)
{
    return (own.weapons.tr_nm && own.picture.range_3d_nm <= *own.weapons.tr_nm + extra_nm);
}

bool condition::enemy_in_my_msr(const Aircraft& own)
{
    return own.weapons.enemy_in_msr;
}

bool condition::enemy_in_my_r_cold(const Aircraft& own)
{
    // Saldırı R_cold: savunma safety=1.1 çarpanı olmadan × cold_shot_factor
    const double threshold_nm = (own.weapons.offensive_r_cold_nm > 0.0)
        ? own.weapons.offensive_r_cold_nm
        : own.weapons.r_cold_nm;
    return (own.picture.range_3d_nm > own.profile.main_weapon.min_range_nm
            && own.picture.range_3d_nm <= threshold_nm);
}

std::optional<double> condition::desired_fire_range_nm(const Aircraft& own, bool snap_mode)
{
    if (enemy_cold(own))
    {
        const double threshold_nm = (own.weapons.offensive_r_cold_nm > 0.0)
            ? own.weapons.offensive_r_cold_nm
            : own.weapons.r_cold_nm;
        return threshold_nm;
    }

    if (snap_mode)
    {
        if (own.weapons.msr_nm)
        {
            return *own.weapons.msr_nm + own.config.snap_fire_offset_nm;
        }
        if (own.weapons.tr_nm)
        {
            return *own.weapons.tr_nm;
        }
        return std::nullopt;
    }

    switch (own.config.fire_policy)
    {
    case FirePolicy::TrOffset:
        if (own.weapons.tr_nm)
        {
            return *own.weapons.tr_nm + own.config.fire_offset_nm;
        }
        return std::nullopt;

    case FirePolicy::MsrPlus:
        if (own.weapons.msr_nm)
        {
            return *own.weapons.msr_nm + own.config.fire_offset_nm;
        }
        if (own.weapons.tr_nm)
        {
            return *own.weapons.tr_nm;
        }
        return std::nullopt;

    case FirePolicy::NezPlus:
    {
        // Banzai: MSR tavanına takılmadan gerçek NEZ + fire_offset_nm bandına kadar basar
        if (own.weapons.enemy_nez_nm > 0.0)
        {
            return std::max(own.profile.main_weapon.min_range_nm + 1.0,
                            own.weapons.enemy_nez_nm + own.config.fire_offset_nm);
        }
        return own.weapons.msr_nm ? own.weapons.msr_nm : own.weapons.tr_nm;
    }
    }
    return own.weapons.tr_nm;
}

bool condition::in_desired_fire_range(const Aircraft& own, double tr_offset_nm)
{
    const bool is_cold_fire_range = (enemy_cold(own) && enemy_in_my_r_cold(own));
    const bool is_beyond_msr = (own.weapons.msr_nm.has_value() && !enemy_in_my_msr(own));
    const bool is_front_fire_range = (!enemy_cold(own) && enemy_in_my_wez(own) && is_beyond_msr
                                      && enemy_in_my_tr_plus(own, tr_offset_nm) && has_viable_shot_catch_margin(own));
    return (is_cold_fire_range || is_front_fire_range);
}

bool condition::in_desired_fire_range_for_pilot(const Aircraft& own, bool snap_mode)
{
    if (enemy_cold(own))
    {
        return enemy_in_my_r_cold(own);
    }
    const std::optional<double> target_nm = desired_fire_range_nm(own, snap_mode);
    if (!target_nm)
    {
        return false;
    }
    const bool is_beyond_msr = (own.weapons.msr_nm.has_value() && !enemy_in_my_msr(own));
    const bool allow_close_shot = ((own.config.fire_policy == FirePolicy::NezPlus
                                    || own.config.fire_policy == FirePolicy::MsrPlus
                                    || snap_mode)
                                   && own.picture.range_3d_nm > own.picture.mar_nm * own.config.mar_defend_scale);
    const bool is_safe_inner = (is_beyond_msr || allow_close_shot);
    return (enemy_in_my_wez(own) && is_safe_inner
            && own.picture.range_3d_nm <= *target_nm
            && has_viable_shot_catch_margin(own));
}

bool condition::in_fire_ata_limit(const Aircraft& own, double fire_ata_limit_deg)
{
    return (std::abs(own.picture.ata_deg) <= fire_ata_limit_deg);
}

bool condition::beyond_mrr(const Aircraft& own)
{
    return (own.picture.range_3d_nm >= own.picture.mrr_nm);
}

bool condition::beyond_drr(const Aircraft& own)
{
    return (own.picture.range_3d_nm >= own.picture.drr_nm + own.config.drr_extra_nm);
}

Aspect condition::enemy_aspect(const Aircraft& own)
{
    return aspect_of(own.picture.ta_deg);
}

Aspect condition::my_aspect(const Aircraft& own)
{
    return aspect_of(own.picture.ata_deg);
}

bool condition::enemy_cold(const Aircraft& own)
{
    return (enemy_aspect(own) == Aspect::Cold);
}

bool condition::enemy_hot(const Aircraft& own)
{
    const Aspect aspect = enemy_aspect(own);
    return (aspect == Aspect::Hot || aspect == Aspect::Flank);
}

bool condition::has_live_missile(const Aircraft& own)
{
    return (own.weapons.launch_pending() || own.weapons.active_missile() != nullptr);
}

bool condition::out_of_missiles(const Aircraft& own)
{
    return (own.weapons.missiles_left() == 0 && !has_live_missile(own));
}

bool condition::has_alive_threat(const Aircraft& own)
{
    return (!own.picture.threats.empty());
}

bool condition::is_dangerous_threat(const Aircraft& own, const Missile& threat)
{
    return is_dangerous_threat(own, threat, 0.0);
}

bool condition::is_dangerous_threat(const Aircraft& own, const Missile& threat, double ata_deg, double safety_nm)
{
    const double closing_kt = own.kinematics.tas_kt * std::cos(ata_deg * DEG_TO_RAD);
    const double alt_ft = threat.has_kinematics
        ? 0.5 * (threat.kinematics.altitude_ft + own.kinematics.altitude_ft)
        : own.kinematics.altitude_ft;
    const double margin_nm = missile_geometry::catch_margin_nm(threat, closing_kt, alt_ft);
    return (threat.target.is_guided && margin_nm >= -safety_nm);
}

bool condition::has_active_threat(const Aircraft& own)
{
    return has_active_threat(own, 0.0);
}

bool condition::has_active_threat(const Aircraft& own, double ata_deg, double safety_nm)
{
    const std::vector<const Missile*>& threats = own.picture.threats;
    return std::any_of(threats.begin(), threats.end(),
                       [&own, ata_deg, safety_nm](const Missile* threat)
                       {
                           return is_dangerous_threat(own, *threat, ata_deg, safety_nm);
                       });
}

bool condition::supporting(const Aircraft& own, double shortfall_tolerance_nm)
{
    const Missile* missile = own.weapons.active_missile();
    const bool is_missile_supporting = (missile != nullptr && !missile->target.is_pitbull
                                        && missile->target.catch_margin_nm >= -shortfall_tolerance_nm);
    return (own.weapons.launch_pending() || is_missile_supporting);
}
