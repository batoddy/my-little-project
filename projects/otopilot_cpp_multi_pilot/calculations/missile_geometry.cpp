#include "calculations/missile_geometry.hpp"

#include <algorithm>
#include <cmath>

#include "calculations/geometry.hpp"
#include "common/formulas.hpp"
#include "common/units.hpp"

namespace
{
    constexpr double UNGUIDED_THREAT_CONE_DEG = 40.0;
    constexpr double REF_ALT_KM = 10.0;
    constexpr double MIN_SCALE_ALT_KM = 2.5;
    constexpr double MAX_SCALE_ALT_KM = 13.5;

    double target_closing_to_missile_kt(const Missile& missile)
    {
        return missile.target.closure_kt - missile.kinematics.tas_kt;
    }

    double effective_missile_alt_ft(const Missile& missile, double fallback_alt_ft)
    {
        if (missile.has_kinematics && missile.kinematics.altitude_ft > 0.0)
        {
            return missile.kinematics.altitude_ft;
        }
        return fallback_alt_ft;
    }

    double closed_distance_scaled_nm(const MissileProfile& profile,
                                     double flight_time_s,
                                     double flown_now_nm,
                                     double added_speed_kt,
                                     double time_ahead_s,
                                     double altitude_ft)
    {
        const double missile_path_nm = missile_geometry::flown_distance_nm(profile, flight_time_s + time_ahead_s, altitude_ft) - flown_now_nm;
        return missile_path_nm + travel_distance_nm(added_speed_kt, time_ahead_s);
    }
}

double missile_geometry::range_nm(const Missile& missile, const Aircraft& target)
{
    return geometry::range_3d_nm(missile.kinematics, target.kinematics);
}

double missile_geometry::closure_kt(const Missile& missile, const Aircraft& target)
{
    return geometry::closure_kt(missile.kinematics, target.kinematics);
}

double missile_geometry::altitude_distance_scale(const MissileProfile& profile, double altitude_ft)
{
    const double h_km = std::clamp(feet_to_meter(altitude_ft) / 1000.0, MIN_SCALE_ALT_KM, MAX_SCALE_ALT_KM);
    const double ref_rm = profile.r_max.a + profile.r_max.b * std::log(REF_ALT_KM);
    const double cur_rm = profile.r_max.a + profile.r_max.b * std::log(h_km);
    if (ref_rm <= 1e-6)
    {
        return 1.0;
    }
    return std::clamp(cur_rm / ref_rm, 0.30, 1.35);
}

double missile_geometry::altitude_time_scale(const MissileProfile& profile, double altitude_ft)
{
    const double h_km = std::clamp(feet_to_meter(altitude_ft) / 1000.0, MIN_SCALE_ALT_KM, MAX_SCALE_ALT_KM);
    const double ref_t = profile.r_max.c + profile.r_max.d * std::log(REF_ALT_KM);
    const double cur_t = profile.r_max.c + profile.r_max.d * std::log(h_km);
    if (ref_t <= 1e-6)
    {
        return 1.0;
    }
    return std::clamp(cur_t / ref_t, 0.30, 1.35);
}

double missile_geometry::flown_distance_nm(const MissileFlightTable& table, double flight_time_s)
{
    const std::size_t last_index = table.distance_nm.size() - 1;
    const double index = std::clamp(flight_time_s / table.step_s, 0.0, static_cast<double>(last_index));
    const std::size_t lower_index = static_cast<std::size_t>(index);
    const std::size_t upper_index = std::min(lower_index + 1, last_index);
    const double fraction = index - static_cast<double>(lower_index);
    return table.distance_nm[lower_index] + fraction * (table.distance_nm[upper_index] - table.distance_nm[lower_index]);
}

double missile_geometry::flown_distance_nm(const MissileProfile& profile, double flight_time_s, double altitude_ft)
{
    const double d_scale = altitude_distance_scale(profile, altitude_ft);
    const double t_scale = altitude_time_scale(profile, altitude_ft);
    return flown_distance_nm(profile.flight_table, flight_time_s / t_scale) * d_scale;
}

std::optional<double> missile_geometry::time_to_close_s(const MissileFlightTable& table, double flight_time_s, double added_speed_kt, double distance_nm)
{
    const double flown_now_nm = flown_distance_nm(table, flight_time_s);
    const double time_left_s = table.flight_end_s - flight_time_s;

    std::optional<double> time_to_close;
    if (distance_nm <= 0.0)
    {
        time_to_close = 0.0;
    }
    double time_ahead_s = 0.0;
    double closed_nm = 0.0;
    while (!time_to_close && time_ahead_s < time_left_s)
    {
        const double next_ahead_s = std::min(time_ahead_s + table.step_s, time_left_s);
        const double next_closed_nm = (flown_distance_nm(table, flight_time_s + next_ahead_s) - flown_now_nm)
                                      + travel_distance_nm(added_speed_kt, next_ahead_s);
        if (next_closed_nm >= distance_nm)
        {
            const double denom = next_closed_nm - closed_nm;
            const double fraction = (denom > 1e-9) ? (distance_nm - closed_nm) / denom : 0.0;
            time_to_close = time_ahead_s + fraction * (next_ahead_s - time_ahead_s);
        }
        time_ahead_s = next_ahead_s;
        closed_nm = next_closed_nm;
    }
    return time_to_close;
}

std::optional<double> missile_geometry::time_to_close_s(const MissileProfile& profile, double flight_time_s, double added_speed_kt, double distance_nm, double altitude_ft)
{
    const MissileFlightTable& table = profile.flight_table;
    const double t_scale = altitude_time_scale(profile, altitude_ft);
    const double effective_end_s = table.flight_end_s * t_scale;
    const double flown_now_nm = flown_distance_nm(profile, flight_time_s, altitude_ft);
    const double time_left_s = effective_end_s - flight_time_s;

    std::optional<double> time_to_close;
    if (distance_nm <= 0.0)
    {
        time_to_close = 0.0;
    }
    double time_ahead_s = 0.0;
    double closed_nm = 0.0;
    while (!time_to_close && time_ahead_s < time_left_s)
    {
        const double next_ahead_s = std::min(time_ahead_s + table.step_s, time_left_s);
        const double next_closed_nm = closed_distance_scaled_nm(profile, flight_time_s, flown_now_nm, added_speed_kt, next_ahead_s, altitude_ft);
        if (next_closed_nm >= distance_nm)
        {
            const double denom = next_closed_nm - closed_nm;
            const double fraction = (denom > 1e-9) ? (distance_nm - closed_nm) / denom : 0.0;
            time_to_close = time_ahead_s + fraction * (next_ahead_s - time_ahead_s);
        }
        time_ahead_s = next_ahead_s;
        closed_nm = next_closed_nm;
    }
    return time_to_close;
}

double missile_geometry::most_closed_nm(const MissileFlightTable& table, double flight_time_s, double added_speed_kt)
{
    const double flown_now_nm = flown_distance_nm(table, flight_time_s);
    const double time_left_s = table.flight_end_s - flight_time_s;

    double most_closed = 0.0;
    double time_ahead_s = 0.0;
    while (time_ahead_s < time_left_s)
    {
        time_ahead_s = std::min(time_ahead_s + table.step_s, time_left_s);
        const double closed_nm = (flown_distance_nm(table, flight_time_s + time_ahead_s) - flown_now_nm)
                                 + travel_distance_nm(added_speed_kt, time_ahead_s);
        most_closed = std::max(most_closed, closed_nm);
    }
    return most_closed;
}

double missile_geometry::most_closed_nm(const MissileProfile& profile, double flight_time_s, double added_speed_kt, double altitude_ft)
{
    const MissileFlightTable& table = profile.flight_table;
    const double t_scale = altitude_time_scale(profile, altitude_ft);
    const double effective_end_s = table.flight_end_s * t_scale;
    const double flown_now_nm = flown_distance_nm(profile, flight_time_s, altitude_ft);
    const double time_left_s = effective_end_s - flight_time_s;

    double most_closed = 0.0;
    double time_ahead_s = 0.0;
    while (time_ahead_s < time_left_s)
    {
        time_ahead_s = std::min(time_ahead_s + table.step_s, time_left_s);
        most_closed = std::max(most_closed, closed_distance_scaled_nm(profile, flight_time_s, flown_now_nm, added_speed_kt, time_ahead_s, altitude_ft));
    }
    return most_closed;
}

std::optional<double> missile_geometry::catch_time_left_s(const Missile& missile, double altitude_ft)
{
    const double gap_nm = missile.target.range_nm - feet_to_nmile(missile.profile.blast_radius_ft);
    const double alt_ft = effective_missile_alt_ft(missile, altitude_ft);
    return time_to_close_s(missile.profile, missile.flight_time_s, target_closing_to_missile_kt(missile), gap_nm, alt_ft);
}

std::optional<double> missile_geometry::pitbull_time_left_s(const MissileProfile& profile, double flight_time_s, double range_nm, double target_closing_kt, double altitude_ft)
{
    const double gap_nm = range_nm - profile.pitbull_range_nm;
    return time_to_close_s(profile, flight_time_s, target_closing_kt, gap_nm, altitude_ft);
}

std::optional<double> missile_geometry::pitbull_time_left_s(const Missile& missile, double target_closing_kt, double altitude_ft)
{
    std::optional<double> pitbull_time_left = 0.0;
    if (!missile.target.is_pitbull)
    {
        const double alt_ft = effective_missile_alt_ft(missile, altitude_ft);
        pitbull_time_left = pitbull_time_left_s(missile.profile, missile.flight_time_s, missile.target.range_nm, target_closing_kt, alt_ft);
    }
    return pitbull_time_left;
}

std::optional<double> missile_geometry::pitbull_time_left_s(const Missile& missile)
{
    return pitbull_time_left_s(missile, target_closing_to_missile_kt(missile), TABLE_REF_ALT_FT);
}

double missile_geometry::catch_margin_nm(const MissileProfile& profile, double flight_time_s, double range_nm, double target_closing_kt, double altitude_ft)
{
    const double gap_nm = range_nm - feet_to_nmile(profile.blast_radius_ft);
    return most_closed_nm(profile, flight_time_s, target_closing_kt, altitude_ft) - gap_nm;
}

double missile_geometry::catch_margin_nm(const Missile& missile, double target_closing_kt, double altitude_ft)
{
    const double alt_ft = effective_missile_alt_ft(missile, altitude_ft);
    return catch_margin_nm(missile.profile, missile.flight_time_s, missile.target.range_nm, target_closing_kt, alt_ft);
}

double missile_geometry::catch_margin_nm(const Missile& missile)
{
    return catch_margin_nm(missile, target_closing_to_missile_kt(missile), TABLE_REF_ALT_FT);
}

bool missile_geometry::is_threat_tracking_or_aimed(const Missile& threat, const Aircraft& target)
{
    const double missile_ata_deg = std::abs(geometry::ata_deg(threat.kinematics, target.kinematics));
    return (threat.target.is_guided || missile_ata_deg <= UNGUIDED_THREAT_CONE_DEG);
}
