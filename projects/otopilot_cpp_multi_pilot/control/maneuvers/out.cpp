#include "control/maneuvers/out.hpp"

#include <algorithm>
#include <cmath>

void Out::enter(const Aircraft& own)
{
    const double entry_ft = own.kinematics.altitude_ft;
    const double descend_ft = std::max(0.0, own.config.out_descend_ft);
    const double floor_ft = own.config.out_floor_ft;
    if (descend_ft <= 0.0)
    {
        target_altitude_ft_ = entry_ft;   // 2D mod: sabit irtifa
    }
    else
    {
        target_altitude_ft_ = std::min(entry_ft, std::max(entry_ft - descend_ft, floor_ft));
    }
    turn_done_ = false;
}

FlightCommand Out::update(const Aircraft& own)
{
    const double away_from_enemy_deg = own.picture.bearing_deg - 180.0;   // düşman tam arkamda
    turn_done_ = turn_done_ || status(own) == ManeuverStatus::Done;   // bir kez bitince kalır: ATA titreşse de gaz değişmez
    const bool is_enemy_closing = (own.picture.closure_kt > 0.0);   // düşman yakınlaşıyorsa tam güçle kaç
    double throttle = std::min(own.config.out_turn_throttle, own.config.max_throttle);
    if (turn_done_ && !is_enemy_closing)
    {
        throttle = std::min(own.config.out_run_throttle, own.config.max_throttle);
    }

    FlightCommand command = own.command;
    command.set_heading_deg(away_from_enemy_deg)
           .set_altitude_ft(target_altitude_ft_)
           .set_throttle(throttle)
           .set_g_limit(own.profile.out_g, own.profile.max_g);   // NEZ/MAR hesabıyla aynı g
    return command;
}

ManeuverStatus Out::status(const Aircraft& own) const
{
    const double enemy_angle_off_nose_deg = std::abs(own.picture.ata_deg);

    ManeuverStatus status = ManeuverStatus::Running;
    if (enemy_angle_off_nose_deg > DONE_ATA_DEG)   // düşman arkamda kaldı
    {
        status = ManeuverStatus::Done;
    }
    return status;
}

