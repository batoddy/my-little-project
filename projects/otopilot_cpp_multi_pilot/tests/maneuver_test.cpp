#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "calculations/engagement.hpp"
#include "calculations/geometry.hpp"
#include "calculations/missile_geometry.hpp"
#include "common/angles.hpp"
#include "common/formulas.hpp"
#include "common/units.hpp"
#include "control/fsm/decisions_fsm.hpp"
#include "control/maneuvers/maneuvers.hpp"
#include "model/missile.hpp"
#include "model/pilot_config.hpp"
#include "model/world.hpp"

namespace
{
    void require(bool condition, const char* label)
    {
        if (!condition)
        {
            throw std::runtime_error(label);
        }
    }

    Aircraft f16()
    {
        Aircraft aircraft;
        aircraft.profile = aircraft_profile("F16");
        return aircraft;
    }

    template <class F> bool rejects(F&& call)
    {
        try { call(); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    }

    void near_angle(double actual_deg, double expected_deg, const char* label)
    {
        require(std::isfinite(actual_deg) && std::abs(wrap_180(actual_deg - expected_deg)) < 1e-6, label);
    }

    void crank_and_threat_status()
    {
        Aircraft own = f16();
        Crank crank;
        own.picture.ta_deg = 20;
        crank.enter(own);
        own.picture.ata_deg = 0;
        require(crank.status(own) == ManeuverStatus::Running, "crank is not satisfied just because radar sees target");
        for (double ata : {57.0, 55.0, -57.0})   // seçilen açı, tolerans sınırı, ters taraf
        {
            own.picture.ata_deg = ata;
            require(crank.is_satisfied(own) == (ata > 0), "crank satisfied only on selected side within tolerance");
        }
        own.picture.ata_deg = 60;
        require(crank.status(own) == ManeuverStatus::Running, "crank loses satisfied outside target angle");
        own.picture.ta_deg = -20;
        crank.enter(own);
        own.picture.ata_deg = -57;
        require(crank.is_satisfied(own), "right crank has negative target ATA");

        Drag drag;
        Notch notch;
        Missile threat;
        own.kinematics.heading_deg = 0;
        own.picture.threat = &threat;
        threat.kinematics.lat_deg = 1;   // füze tam önümde
        require(drag.status(own) == ManeuverStatus::Running && notch.status(own) == ManeuverStatus::Running,
                "missile ahead satisfies neither drag nor notch");
        threat.kinematics.lat_deg = -1;  // füze tam arkamda
        require(drag.is_satisfied(own), "drag satisfied with missile behind");
        threat.kinematics.lat_deg = 0;
        threat.kinematics.lon_deg = 1;   // füze 3 hizamda
        require(notch.is_satisfied(own) && !drag.is_satisfied(own), "notch satisfied with missile on beam");

        own.picture.threat = nullptr;    // füze yok: düşman uçağa göre
        own.picture.ata_deg = -90;
        require(notch.is_satisfied(own), "notch uses enemy aircraft without missile");
        own.picture.ata_deg = 179;
        require(drag.is_satisfied(own) && !notch.is_satisfied(own), "drag uses enemy aircraft without missile");
        own.picture.bearing_deg = 30;
        near_angle(drag.update(own).heading_deg(), -150, "drag turns tail to enemy aircraft without missile");
        own.picture.ata_deg = 20;
        near_angle(notch.update(own).heading_deg(), -60, "notch beams enemy aircraft without missile");
        require(drag.status(own) != ManeuverStatus::Done && notch.status(own) != ManeuverStatus::Done,
                "drag and notch never signal done");
    }

    void flank_status_and_configuration()
    {
        Aircraft own;
        Flank flank;
        flank.set(40, 3);
        own.picture.ata_deg = 40;
        own.picture.ta_deg = 10;
        require(!flank.is_satisfied(own), "flank tests target aspect rather than own nose angle");
        for (double ta : {37.0, 43.0})
        {
            own.picture.ta_deg = ta;
            require(flank.is_satisfied(own), "flank includes angle boundaries");
        }
        own.picture.ta_deg = 44;
        require(flank.status(own) == ManeuverStatus::Running, "overshooting flank loses satisfied rather than becoming done");
        own.picture.ta_deg = -40;
        require(!flank.is_satisfied(own), "flank distinguishes target side");
        flank.set(-40);
        require(flank.is_satisfied(own), "flank can hold left side");
        flank.set(179, 3);
        own.picture.ta_deg = -179;
        require(flank.is_satisfied(own), "flank angle error wraps across 180");
        flank.set(320, 0);
        own.picture.ta_deg = -40;
        require(flank.is_satisfied(own), "flank wraps configured angle");

        for (double invalid_tolerance : {-1.0, 181.0, std::numeric_limits<double>::infinity()})
        {
            require(rejects([&] { flank.set(20, invalid_tolerance); }) && flank.is_satisfied(own),
                    "invalid setup leaves previous configuration intact");
        }
        require(rejects([&] { flank.set(std::numeric_limits<double>::quiet_NaN()); }), "flank rejects non-finite target angle");
    }

    void flank_guidance()
    {
        Aircraft own = f16();
        own.command.set_altitude_ft(30000);
        own.kinematics.heading_deg = 70;
        own.picture.bearing_deg = 180;
        own.picture.range_2d_nm = 10;
        own.picture.los_nm.north = -10;
        own.picture.enemy_velocity_ned_kt.north = 450;
        own.picture.ta_deg = 0;
        Flank flank;
        flank.set(40);
        flank.enter(own);   // menzil 10 NM'de kilitlenir
        const FlightCommand right = flank.update(own);
        require(right.heading_deg() > 0, "flank moves right toward positive target aspect");
        flank.set(-40);
        const FlightCommand left = flank.update(own);
        require(left.heading_deg() < 0, "flank moves left toward negative target aspect");
        require(right.altitude_ft() == 30000 && right.throttle() == throttle::DEFAULT, "flank preserves altitude and selects throttle");
        own.profile.max_g = 2;
        require(*flank.update(own).g_limit() == 2, "flank respects aircraft g limit");

        own.picture.ta_deg = 40;
        own.picture.bearing_deg = -140;
        own.picture.los_nm.north = -10 * std::cos(40 * DEG_TO_RAD);
        own.picture.los_nm.east = -10 * std::sin(40 * DEG_TO_RAD);
        flank.set(40);
        require(flank.is_satisfied(own), "flank is satisfied at target aspect");
        near_angle(flank.update(own).heading_deg(), 0, "at target aspect flank follows moving enemy rather than turning toward it");
        own.picture.enemy_velocity_ned_kt.north = 0;
        near_angle(flank.update(own).heading_deg(), 70, "zero guidance velocity retains current heading");
    }

    void hold_locks_and_reenters()
    {
        Aircraft own = f16();
        own.kinematics.heading_deg = 179;
        own.kinematics.altitude_ft = 30000;
        Maneuvers maneuvers;
        maneuvers.fly(own, maneuvers.hold);
        require(maneuvers.hold.is_satisfied(own), "hold is satisfied at entry");
        own.kinematics.heading_deg = -179;
        require(maneuvers.hold.is_satisfied(own), "hold heading tolerance wraps across 180");
        own.kinematics.altitude_ft = 30101;
        require(!maneuvers.hold.is_satisfied(own), "hold detects altitude drift independently");
        own.kinematics.heading_deg = 160;
        own.kinematics.altitude_ft = 30000;
        require(!maneuvers.hold.is_satisfied(own), "hold detects heading drift independently");
        own.kinematics.altitude_ft = 28000;
        maneuvers.fly(own, maneuvers.hold);
        near_angle(own.command.heading_deg(), 179, "continuous hold keeps entry heading");
        require(own.command.altitude_ft() == 30000, "continuous hold corrects to entry altitude");
        maneuvers.fly(own, maneuvers.commit);
        maneuvers.fly(own, maneuvers.hold);
        near_angle(own.command.heading_deg(), 160, "hold reentry captures new heading");
        require(own.command.altitude_ft() == 28000, "hold reentry captures new altitude");
    }

    void offset_and_heading_status()
    {
        Aircraft own = f16();
        own.picture.bearing_deg = 170;
        Offset offset;
        offset.set(40, ManeuverSide::Right);
        near_angle(offset.update(own).heading_deg(), -150, "offset wraps right heading");
        own.picture.ata_deg = -40;
        require(offset.is_satisfied(own), "right offset has negative target ATA");
        own.picture.ata_deg = 40;
        require(!offset.is_satisfied(own), "opposite offset side is not satisfied");
        offset.set(40, ManeuverSide::Left);
        near_angle(offset.update(own).heading_deg(), 130, "offset left heading");
        require(offset.is_satisfied(own), "left offset has positive target ATA");
        for (double invalid_deg : {-1.0, 181.0, std::numeric_limits<double>::quiet_NaN()})
        {
            require(rejects([&] { offset.set(invalid_deg, ManeuverSide::Right); }) && offset.is_satisfied(own),
                    "offset validates before changing configuration");
        }

        FlyHeading heading;
        heading.set(181);
        own.kinematics.heading_deg = 179;
        require(heading.is_satisfied(own), "fly heading uses wrapped tolerance");
        own.kinematics.heading_deg = 175;
        require(!heading.is_satisfied(own), "fly heading loses satisfied after drift");
        near_angle(heading.update(own).heading_deg(), -179, "fly heading keeps configured course");

        Beam beam;
        own.picture.ata_deg = 20;
        beam.enter(own);
        own.picture.ata_deg = 90;
        require(beam.is_satisfied(own), "beam selected side is satisfied");
        own.picture.ata_deg = -90;
        require(!beam.is_satisfied(own), "beam opposite side is not satisfied");
        Commit commit;
        for (double ata : {2.0, 3.0})
        {
            own.picture.ata_deg = ata;
            require(commit.is_satisfied(own) == (ata == 2.0), "commit alignment is satisfied then lost");
        }
    }

    void pursuit_and_collision_status()
    {
        Aircraft own = f16();
        own.picture.bearing_deg = 170;
        own.picture.los_rate_deg_s = 1;
        own.picture.enemy_velocity_ned_kt.east = -100;
        Pursuit lead, lag, pure;
        lead.set(PursuitMode::Lead);
        lag.set(PursuitMode::Lag);
        pure.set(PursuitMode::Pure);
        near_angle(lead.update(own).heading_deg(), -170, "lead crosses wrap boundary");
        near_angle(lag.update(own).heading_deg(), 155, "lag is behind positive LOS motion");
        near_angle(pure.update(own).heading_deg(), 170, "pure tracks bearing");
        own.kinematics.heading_deg = -170;
        require(lead.is_satisfied(own), "lead tests its own target course");
        own.picture.los_rate_deg_s = -1;
        require(!lead.is_satisfied(own), "reversed LOS changes lead side in the original implementation");
        own.picture.enemy_velocity_ned_kt.east = 100;
        require(!lead.is_satisfied(own), "lead heading is not aligned after LOS reversal");
        near_angle(lead.update(own).heading_deg(), 150, "lead follows negative LOS motion");
        own.picture.los_rate_deg_s = 0;
        own.picture.enemy_velocity_ned_kt = {};
        own.kinematics.heading_deg = 170;
        require(lead.is_satisfied(own) && lag.is_satisfied(own) && pure.is_satisfied(own), "zero LOS motion uses pure course");
        require(std::abs(geometry::lateral_speed_kt(0, Ned{100, 200, 0}) - 200) < 1e-9,
                "lateral speed is target east component when looking north");
        require(std::abs(geometry::lateral_speed_kt(90, Ned{100, 200, 0}) + 100) < 1e-9,
                "lateral speed is negative target north component when looking east");

        Pursuit collision;
        collision.set(PursuitMode::Collision);
        own.picture.range_2d_nm = 20;
        own.picture.closure_kt = -100;
        require(!collision.is_satisfied(own), "constant bearing while separating is not collision success");
        own.picture.closure_kt = 100;
        own.kinematics.heading_deg = 150;
        require(collision.is_satisfied(own), "constant bearing while closing is satisfied");
        near_angle(collision.update(own).heading_deg(), 150, "collision retains intercept course at zero LOS motion");
        own.picture.los_rate_deg_s = 0.2;
        require(!collision.is_satisfied(own), "collision detects LOS drift");
        require(collision.update(own).heading_deg() > 150, "collision corrects toward LOS drift");
    }

    void explicit_g_limits()
    {
        Aircraft own = f16();
        own.profile.max_g = 2;
        own.kinematics.altitude_ft = 30000;
        Missile threat;
        threat.kinematics.lat_deg = 1;
        own.picture.threat = &threat;
        Maneuvers maneuvers;
        Maneuver* implemented[] = {&maneuvers.hold, &maneuvers.out, &maneuvers.commit, &maneuvers.recommit,
            &maneuvers.crank, &maneuvers.beam, &maneuvers.notch, &maneuvers.drag, &maneuvers.offset,
            &maneuvers.flank, &maneuvers.fly_heading, &maneuvers.pursuit};
        for (Maneuver* maneuver : implemented)
        {
            own.command.set_g_limit(9, 9);
            maneuvers.fly(own, *maneuver);
            require(own.command.g_limit().has_value() && *own.command.g_limit() == 2,
                    "each implemented maneuver replaces previous g limit and respects profile max");
        }
        own.picture.threat = nullptr;
        require(*maneuvers.notch.update(own).g_limit() == 2 && *maneuvers.drag.update(own).g_limit() == 2,
                "threat maneuvers set g limits even without a threat");
    }

    void advance(Kinematics& kinematics, double time_s)
    {
        const double earth_radius_nm = meter_to_nmile(6371000.0);
        kinematics.lat_deg += travel_distance_nm(kinematics.velocity_ned_kt.north, time_s) / earth_radius_nm * RAD_TO_DEG;
        kinematics.lon_deg += travel_distance_nm(kinematics.velocity_ned_kt.east, time_s)
                              / (earth_radius_nm * std::cos(kinematics.lat_deg * DEG_TO_RAD)) * RAD_TO_DEG;
    }

    // Yalın kinematik kontrol: aynı hızdaki hareketli hedefte açıya yaklaşma ve açı bozulunca yeniden edinme.
    void flank_tracks_moving_target(double target_ta_deg)
    {
        World world;
        Aircraft& own = world.fighter;
        Aircraft& enemy = world.hostile;
        own.id = "blue";
        enemy.id = "red";
        own.profile = enemy.profile = aircraft_profile("F16");
        own.kinematics.tas_kt = enemy.kinematics.tas_kt = 450;
        own.kinematics.altitude_ft = enemy.kinematics.altitude_ft = 30000;
        enemy.kinematics.velocity_ned_kt.north = 450;
        own.kinematics.lat_deg = 8.0 / meter_to_nmile(6371000.0) * RAD_TO_DEG;
        Flank flank;
        flank.set(target_ta_deg);
        world.update();
        flank.enter(own);   // menzil 8 NM'de kilitlenir
        for (int step = 0; step < 900; ++step)
        {
            world.update();
            if (step == 450)
            {
                require(flank.is_satisfied(own), "moving target flank converges to configured side");
                flank.set(-target_ta_deg);
                require(!flank.is_satisfied(own), "new flank target clears satisfaction without a restart");
            }
            own.command = flank.update(own);
            own.kinematics.heading_deg = own.command.heading_deg();
            own.kinematics.velocity_ned_kt.north = 450 * std::cos(own.kinematics.heading_deg * DEG_TO_RAD);
            own.kinematics.velocity_ned_kt.east = 450 * std::sin(own.kinematics.heading_deg * DEG_TO_RAD);
            advance(own.kinematics, 1);
            advance(enemy.kinematics, 1);
        }
        world.update();
        require(flank.status(own) != ManeuverStatus::Done, "holding flank never signals done");
    }

    void multi_pilot_presets_and_envelopes()
    {
        const auto& preset_list = pilot_presets::names();
        require(preset_list.size() == 6, "expected exactly 6 pilot presets");
        require(rejects([] { (void)pilot_presets::make("olmayan_pilot", true); }), "unknown preset rejected");

        for (const std::string& name : preset_list)
        {
            Aircraft own = f16();
            own.kinematics.altitude_ft = 32808.4;
            own.kinematics.tas_kt = 580.0;
            own.picture.bearing_deg = 0.0;
            own.picture.ata_deg = 10.0;
            own.picture.ta_deg = 10.0;
            own.picture.range_2d_nm = 25.0;
            own.picture.range_3d_nm = 25.0;
            own.picture.closure_kt = 400.0;

            const PilotConfig cfg2d = pilot_presets::make(name, true, 42, 0.10);
            pilot_presets::apply_to_aircraft(own, cfg2d);
            require(own.profile.max_g <= 4.0 + 1e-9, "2D preset clamps max_g to 4g");
            require(own.profile.out_g <= 4.0 + 1e-9, "2D preset clamps out_g to 4g");
            require(own.config.max_throttle <= throttle::MRT + 1e-9, "2D preset disables afterburner");

            Maneuvers m;
            m.out.enter(own);
            const FlightCommand out_cmd = m.out.update(own);
            require(std::abs(out_cmd.altitude_ft() - 32808.4) < 1e-6, "2D Out keeps constant altitude");
            require(out_cmd.throttle() <= throttle::MRT + 1e-9, "2D Out obeys MRT throttle cap");
            require(out_cmd.g_limit().has_value() && *out_cmd.g_limit() <= 4.0 + 1e-9, "2D Out obeys 4g cap");

            const FlightCommand drag_cmd = m.drag.update(own);
            require(drag_cmd.throttle() <= throttle::MRT + 1e-9, "2D Drag obeys MRT throttle cap");
            const FlightCommand rec_cmd = m.recommit.update(own);
            require(rec_cmd.throttle() <= throttle::MRT + 1e-9, "2D Recommit obeys MRT throttle cap");

            Aircraft own3d = f16();
            own3d.kinematics.altitude_ft = 32808.4;
            const PilotConfig cfg3d = pilot_presets::make(name, false, 0, 0.0);
            pilot_presets::apply_to_aircraft(own3d, cfg3d);
            require(own3d.profile.out_g >= 6.0 - 1e-9, "3D preset restores 6g out");
            m.out.enter(own3d);
            const FlightCommand out3d = m.out.update(own3d);
            require(out3d.altitude_ft() < 30000.0, "3D Out descends by 3300 ft");
            require(out3d.throttle() > 0.9, "3D Out uses afterburner");
        }
    }

    void core_math_fixes_and_tactics()
    {
        // 1. Altitude scaling: 10 km -> 1.0, 20k ft -> < 0.80, 10k ft -> < 0.50
        const double d10 = missile_geometry::altitude_distance_scale(AIM120C, missile_geometry::TABLE_REF_ALT_FT);
        const double t10 = missile_geometry::altitude_time_scale(AIM120C, missile_geometry::TABLE_REF_ALT_FT);
        require(std::abs(d10 - 1.0) < 1e-6 && std::abs(t10 - 1.0) < 1e-6, "10 km altitude scale is exact 1.0");
        require(missile_geometry::altitude_distance_scale(AIM120C, 20000.0) < 0.80, "20k ft missile scale shrinks");
        require(missile_geometry::altitude_distance_scale(AIM120C, 10000.0) < 0.50, "10k ft missile scale shrinks sharply");

        // 2. Offensive R_cold < Defensive R_cold
        World world;
        world.fighter = f16();
        world.hostile = f16();
        world.fighter.id = "blue";
        world.hostile.id = "red";
        pilot_presets::apply_to_aircraft(world.fighter, pilot_presets::make("standart_skate", true));
        pilot_presets::apply_to_aircraft(world.hostile, pilot_presets::make("standart_skate", true));
        world.fighter.kinematics.altitude_ft = world.hostile.kinematics.altitude_ft = 32808.4;
        world.fighter.kinematics.tas_kt = world.hostile.kinematics.tas_kt = 580.0;
        world.hostile.kinematics.lat_deg = 0.5;
        world.update();
        require(world.fighter.weapons.offensive_r_cold_nm < world.fighter.weapons.r_cold_nm * 0.80,
                "offensive R_cold strips 1.1 safety and applies cold_shot_factor");

        // 3. S-Crank side flip locks against TA auto-revert
        Aircraft own = f16();
        own.picture.ta_deg = 25.0;   // Left crank initially
        Crank crank;
        crank.enter(own);
        require(crank.side() == ManeuverSide::Left, "crank starts Left when TA > 0");
        crank.flip_side();
        require(crank.side() == ManeuverSide::Right, "S-Crank flips to Right");
        (void)crank.update(own);
        require(crank.side() == ManeuverSide::Right, "S-Crank keeps flipped side despite TA > 0");

        // 4. Notch -> Drag two-stage defense (flank_notcher)
        Aircraft notcher = f16();
        pilot_presets::apply_to_aircraft(notcher, pilot_presets::make("flank_notcher", true));
        notcher.kinematics.altitude_ft = 32808.4;
        notcher.kinematics.tas_kt = 580.0;
        Missile threat;
        threat.profile = AIM120C;
        threat.state = MissileState::InFlight;
        threat.has_kinematics = true;
        threat.kinematics.altitude_ft = 32808.4;
        threat.target.is_guided = true;
        threat.target.range_nm = 12.0;
        notcher.picture.threats = {&threat};
        notcher.picture.threat = &threat;
        require(decide::keep_cold_defending(notcher, false, 2.0).choice == ColdDefenseAction::Notch,
                "flank_notcher uses Notch while threat > min_range and timer < notch_max_s");
        require(decide::keep_cold_defending(notcher, false, 14.0).choice == ColdDefenseAction::KeepRunning,
                "flank_notcher falls back to Out after notch_max_s");
        threat.target.range_nm = 4.0;
        require(decide::keep_cold_defending(notcher, false, 2.0).choice == ColdDefenseAction::KeepRunning,
                "flank_notcher aborts Notch immediately if threat closes inside min range");

        // 5. MAR interrupt escapes via Out, NOT permanent Abort
        Aircraft banzai = f16();
        pilot_presets::apply_to_aircraft(banzai, pilot_presets::make("banzai", true));
        banzai.picture.ta_deg = 0.0;
        banzai.picture.mar_nm = 15.0;
        banzai.picture.range_3d_nm = 10.0;
        require(decide::is_abort_needed(banzai).choice == AbortDecision::EscapeOut,
                "MAR violation triggers EscapeOut instead of permanent Abort");
    }
}

int main()
{
    try
    {
        crank_and_threat_status();
        flank_status_and_configuration();
        flank_guidance();
        hold_locks_and_reenters();
        offset_and_heading_status();
        pursuit_and_collision_status();
        explicit_g_limits();
        flank_tracks_moving_target(40);
        flank_tracks_moving_target(-40);
        multi_pilot_presets_and_envelopes();
        core_math_fixes_and_tactics();
        std::cout << "All maneuver, core math, and 6-pilot checks passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
