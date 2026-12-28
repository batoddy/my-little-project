#include "control/fsm/decisions_fsm.hpp"

#include <cmath>
#include <optional>

#include "calculations/engagement.hpp"
#include "calculations/missile_geometry.hpp"
#include "calculations/trade.hpp"
#include "control/conditions.hpp"
#include "model/missile.hpp"

namespace
{
    bool has_pitbull_threat_in_crank(const Aircraft& own, double crank_ata_deg, double escape_safety_nm)
    {
        for (const Missile* threat : own.picture.threats)
        {
            if (threat->target.is_pitbull && condition::is_dangerous_threat(own, *threat, crank_ata_deg, escape_safety_nm))
            {
                return true;
            }
        }
        return false;
    }

    // Düşman cold ise ya da pilot MRR'de hemen recommit istiyorsa MRR'de; değilse önce DRR, bekleme dolunca MRR.
    bool is_ready_to_recommit_range(const Aircraft& own, double wait_elapsed_s)
    {
        const PilotConfig& cfg = own.config;
        const bool is_mrr_allowed = (cfg.recommit_on_mrr_immediately
                                     || condition::enemy_cold(own)
                                     || wait_elapsed_s >= cfg.drr_wait_max_s);
        const bool is_at_drr = condition::beyond_drr(own);
        const bool is_at_mrr = (is_mrr_allowed && condition::beyond_mrr(own));
        return (is_at_drr || is_at_mrr);
    }

    ApproachMethod approach_for_config(const Aircraft& own, bool snap_mode)
    {
        if (snap_mode)
        {
            return ApproachMethod::PurePursuit;
        }
        switch (own.config.approach)
        {
        case ApproachStyle::Pure:      return ApproachMethod::PurePursuit;
        case ApproachStyle::Lead:      return ApproachMethod::LeadPursuit;
        case ApproachStyle::Lag:       return ApproachMethod::LagPursuit;
        case ApproachStyle::Collision: return ApproachMethod::CollisionPursuit;
        case ApproachStyle::Offset:    return ApproachMethod::Offset;
        case ApproachStyle::Flank:     return ApproachMethod::Flank;
        }
        return ApproachMethod::PurePursuit;
    }
}

// ========================================================================================================
// KESİNTİLER — MAR ihlali kalıcı Abort değil, güvenli Out/ColdDefend kaçışına gider!
// ========================================================================================================

Decision<AbortDecision> decide::is_abort_needed(const Aircraft& own)
{
    const double mar_limit_nm = own.picture.mar_nm * own.config.mar_defend_scale;
    if (!condition::enemy_cold(own) && own.picture.range_3d_nm <= mar_limit_nm)
    {
        return {AbortDecision::EscapeOut, "MAR siniri: mesafe acmak icin out"};
    }
    return {AbortDecision::KeepEngaging, "MAR disindayim"};
}

// ========================================================================================================
// COMMIT  —  pilotun FirePolicy'sine ve ApproachStyle'ına göre yaklaşma ve atış
// ========================================================================================================

Decision<FireAction, ApproachMethod> decide::fire_timing(const Aircraft& own, bool snap_mode)
{
    const PilotConfig& cfg = own.config;
    const bool is_enemy_cold = condition::enemy_cold(own);
    const bool allow_close_shot = ((cfg.fire_policy == FirePolicy::NezPlus
                                    || cfg.fire_policy == FirePolicy::MsrPlus
                                    || snap_mode)
                                   && own.picture.range_3d_nm > own.picture.mar_nm * cfg.mar_defend_scale);
    const bool is_too_close_for_shot = (!is_enemy_cold && !allow_close_shot
                                        && (!own.weapons.msr_nm.has_value() || condition::enemy_in_my_msr(own)));
    const bool is_at_fire_point = condition::in_desired_fire_range_for_pilot(own, snap_mode);
    const bool is_nose_in_fire_limit = condition::in_fire_ata_limit(own, cfg.firing_ata_limit_deg);
    const bool use_mar_support = (!is_enemy_cold
                                  && (own.weapons.enemy_in_tr
                                      || snap_mode
                                      || cfg.fire_policy == FirePolicy::MsrPlus
                                      || cfg.fire_policy == FirePolicy::NezPlus));

    ApproachMethod method = approach_for_config(own, snap_mode);

    // Offset / Flank ile yaklaşırken atış bandına yaklaşıldığında burnu hedefe çevir (yoksa |ATA| > 25° kalır, atamaz)
    if (method == ApproachMethod::Offset || method == ApproachMethod::Flank)
    {
        const std::optional<double> target_nm = condition::desired_fire_range_nm(own, snap_mode);
        const bool near_fire_band = (target_nm && own.picture.range_3d_nm <= *target_nm + cfg.turn_to_fire_buffer_nm);
        if (is_at_fire_point || near_fire_band)
        {
            method = ApproachMethod::PurePursuit;
        }
    }

    if (own.weapons.missiles_left() == 0)
    {
        return {FireAction::ReassessMidEngagement, "atacak fuzem kalmadi", method};
    }
    if (is_too_close_for_shot)
    {
        return {FireAction::Out, "MSR icindeyim: mesafe acmak icin out", method};
    }
    if (is_at_fire_point && is_nose_in_fire_limit && use_mar_support)
    {
        return {FireAction::FireAndSupportMar, snap_mode ? "snapshot: MAR destekli atis" : "yakin bant: MAR destekli atis", method};
    }
    if (is_at_fire_point && is_nose_in_fire_limit)
    {
        return {FireAction::FireAndSupportDor, is_enemy_cold ? "dusman cold, saldiri R_cold icinde" : "atis bandina girdim (DOR)", method};
    }
    if (is_at_fire_point && !is_nose_in_fire_limit)
    {
        return {FireAction::HoldFire, "atis bandindayim: burun ceviriyorum", ApproachMethod::PurePursuit};
    }
    return {FireAction::HoldFire, "atis noktasina yaklasiyorum", method};
}

// ========================================================================================================
// SUPPORT  —  füzem havada, tehdit yok
// ========================================================================================================

Decision<SupportAction> decide::when_to_stop_support(const Aircraft& own, SupportExit exit_mode, double support_elapsed_s, bool snap_mode)
{
    const PilotConfig& cfg = own.config;
    const Missile* my_missile = own.weapons.active_missile();
    const bool is_mar_exit = (exit_mode == SupportExit::Mar);
    const double current_exit_nm = is_mar_exit
        ? (own.picture.mar_nm + cfg.mar_exit_margin_nm)
        : (own.picture.dor_nm + cfg.dor_exit_offset_nm);
    const double crank_exit_nm = is_mar_exit
        ? (own.picture.crank_mar_nm + cfg.mar_exit_margin_nm)
        : (own.picture.crank_dor_nm + cfg.dor_exit_offset_nm);

    const bool is_in_exit_range = (own.picture.range_3d_nm <= current_exit_nm);
    const std::optional<double> time_to_exit_s = trade::time_to_exit_range_in_crank_s(own, crank_exit_nm);
    const std::optional<double> my_pitbull_time_left_s = (my_missile != nullptr) ? my_missile->target.pitbull_time_left_s : std::nullopt;
    const bool is_pitbull_after_exit = (time_to_exit_s && (!my_pitbull_time_left_s
                                        || *my_pitbull_time_left_s > *time_to_exit_s + cfg.late_pitbull_margin_s));

    if (is_in_exit_range)
    {
        return {SupportAction::Out, is_mar_exit ? "MAR + emniyete ulasildi" : "DOR cikisina ulasildi"};
    }
    if (own.weapons.launch_pending())
    {
        return {SupportAction::KeepSupporting, "fuzem henuz ucmadi"};
    }
    if (my_missile == nullptr)
    {
        return {SupportAction::ReassessMidEngagement, "fuzem bitti"};
    }
    if (my_missile->target.is_pitbull)
    {
        return {SupportAction::ReassessMidEngagement, "fuzem pitbull"};
    }
    if (my_missile->target.catch_margin_nm < -cfg.catch_shortfall_tol_nm)
    {
        return {SupportAction::ReassessMidEngagement, "fuzem dusmana yetisemiyor"};
    }
    if (!snap_mode && cfg.max_support_s > 0.0 && support_elapsed_s >= cfg.max_support_s)
    {
        return {SupportAction::Out, "pump destek suresi doldu: out"};
    }
    if (is_pitbull_after_exit)
    {
        return {SupportAction::Out, is_mar_exit ? "fuzem MAR'dan once pitbull olamiyor" : "fuzem DOR'dan once pitbull olamiyor"};
    }
    return {SupportAction::KeepSupporting, "destek suruyor"};
}

// ========================================================================================================
// SUPPORT_W_THREAT  —  füzem havada, bana gelen füze de var
// ========================================================================================================

Decision<SupportWithThreatAction> decide::when_to_stop_support_with_threat(const Aircraft& own, double support_elapsed_s, bool snap_mode)
{
    const PilotConfig& cfg = own.config;
    const Missile* threat = own.picture.threat;
    const Missile* my_missile = own.weapons.active_missile();

    const double crank_ata_deg = engagement::crank_ata_deg(own);
    const double my_crank_closing_kt = engagement::crank_own_closure_kt(own);
    const double threat_alt_ft = (threat != nullptr && threat->has_kinematics)
        ? 0.5 * (threat->kinematics.altitude_ft + own.kinematics.altitude_ft)
        : own.kinematics.altitude_ft;
    const double my_missile_alt_ft = (my_missile != nullptr && my_missile->has_kinematics)
        ? my_missile->kinematics.altitude_ft
        : own.kinematics.altitude_ft;

    const double effective_escape_safety_nm = snap_mode ? cfg.snap_escape_safety_nm : cfg.escape_safety_nm;
    const std::optional<double> latest_break_time_left_s = trade::latest_break_time_left_s(own, effective_escape_safety_nm);
    const std::optional<double> threat_pitbull_time_left_s = (threat != nullptr)
        ? missile_geometry::pitbull_time_left_s(*threat, my_crank_closing_kt, threat_alt_ft)
        : std::nullopt;
    const std::optional<double> my_pitbull_time_left_s = (my_missile != nullptr)
        ? missile_geometry::pitbull_time_left_s(*my_missile, own.picture.enemy_crank_closing_kt, my_missile_alt_ft)
        : std::nullopt;

    const bool is_threat_gone = (!condition::has_active_threat(own, crank_ata_deg));
    const bool crank_defends = (!condition::has_active_threat(own, crank_ata_deg, effective_escape_safety_nm));
    const bool is_threat_pitbull = has_pitbull_threat_in_crank(own, crank_ata_deg, effective_escape_safety_nm);

    // Simetrik atışta 0.1 s sonra datalink koparmayı önleyen histerezis
    const bool is_my_pitbull_before_threat = (my_pitbull_time_left_s && threat_pitbull_time_left_s
                                              && *my_pitbull_time_left_s <= *threat_pitbull_time_left_s + cfg.pitbull_tie_hysteresis_s);
    const bool is_my_pitbull_before_break = (my_pitbull_time_left_s && latest_break_time_left_s
                                             && *my_pitbull_time_left_s <= *latest_break_time_left_s + 1.5);

    if (own.weapons.launch_pending())
    {
        return {SupportWithThreatAction::KeepSupporting, "fuzem henuz ucmadi"};
    }
    if (my_missile == nullptr)
    {
        return {SupportWithThreatAction::ReassessMidEngagement, "fuzem bitti"};
    }
    if (my_missile->target.is_pitbull)
    {
        return {SupportWithThreatAction::ReassessMidEngagement, "fuzem pitbull"};
    }
    if (my_missile->target.catch_margin_nm < -cfg.catch_shortfall_tol_nm)
    {
        return {SupportWithThreatAction::ReassessMidEngagement, "fuzem dusmana yetisemiyor"};
    }
    if (is_threat_gone)
    {
        return {SupportWithThreatAction::Support, "tehdit etkisiz kaldi: destege devam"};
    }
    if (!snap_mode && cfg.max_support_s > 0.0 && support_elapsed_s >= cfg.max_support_s)
    {
        return {SupportWithThreatAction::ColdDefend, "pump destek suresi doldu: kac"};
    }
    if (crank_defends)
    {
        return {SupportWithThreatAction::KeepSupporting, "crank tehdidi sonumluyor: destege devam"};
    }
    if (!latest_break_time_left_s)
    {
        return {SupportWithThreatAction::ColdDefend, is_threat_pitbull ? "tehdit pitbull: kac" : "kacis ani geldi: kac"};
    }
    if (is_my_pitbull_before_threat || is_my_pitbull_before_break)
    {
        return {SupportWithThreatAction::KeepSupporting,
                is_my_pitbull_before_threat ? "fuzem tehditten once pitbull olur" : "fuzem kacmam gerekmeden pitbull olur"};
    }
    return {SupportWithThreatAction::ColdDefend, "fuzem vaktinde pitbull olmuyor: kac"};
}

// ========================================================================================================
// TRADE  —  bana tehlikeli füze geliyor, desteklediğim füzem yok
// ========================================================================================================

Decision<TradeAction, TradeManeuver> decide::trade_decision(const Aircraft& own, bool snap_mode)
{
    const PilotConfig& cfg = own.config;
    const Missile* my_missile = own.weapons.active_missile();

    const double effective_escape_safety_nm = snap_mode ? cfg.snap_escape_safety_nm : cfg.escape_safety_nm;
    const double crank_ata_deg = engagement::crank_ata_deg(own);
    const std::optional<double> latest_break_time_left_s = trade::latest_break_time_left_s(own, effective_escape_safety_nm);
    const bool crank_defends = (!condition::has_active_threat(own, crank_ata_deg, effective_escape_safety_nm));
    const bool can_crank_defend_after_fire = trade::crank_defends_after_turn_to_fire(own, effective_escape_safety_nm, cfg.firing_ata_limit_deg);
    const std::optional<double> fire_slack_s = trade::fire_slack_time_s(own, effective_escape_safety_nm, cfg.firing_ata_limit_deg);
    const double my_catch_if_fire_now_nm = missile_geometry::catch_margin_nm(
        own.profile.main_weapon, 0.0, own.picture.range_3d_nm, own.picture.enemy_crank_closing_kt, own.kinematics.altitude_ft);

    const bool is_threat_gone = (!condition::has_active_threat(own));
    const bool is_threat_pitbull = has_pitbull_threat_in_crank(own, crank_ata_deg, effective_escape_safety_nm);
    const bool is_escape_required_now = (!crank_defends && (is_threat_pitbull || !latest_break_time_left_s));
    const bool has_catching_pitbull_missile = (my_missile != nullptr && my_missile->target.is_pitbull
                                               && my_missile->target.catch_margin_nm >= -cfg.catch_shortfall_tol_nm);

    const bool has_missile_to_fire = (own.weapons.missiles_left() > 0);
    const bool is_enemy_in_wez = condition::enemy_in_my_wez(own);
    const bool is_at_desired_range = condition::in_desired_fire_range_for_pilot(own, snap_mode);
    const bool is_nose_in_fire_limit = condition::in_fire_ata_limit(own, cfg.firing_ata_limit_deg);
    const bool can_my_missile_catch = (my_catch_if_fire_now_nm >= cfg.min_fire_catch_margin_nm);
    const bool can_support_if_fire_now = (can_my_missile_catch && (can_crank_defend_after_fire || (fire_slack_s && *fire_slack_s >= 0.0)));
    const bool has_time_to_close_in = (fire_slack_s && *fire_slack_s > cfg.fire_slack_min_s);

    const bool should_fire_at_desired_range = (has_missile_to_fire && is_at_desired_range && can_support_if_fire_now);
    const bool should_drain_with_crank = (has_missile_to_fire && !is_at_desired_range && crank_defends);
    const bool should_close_in_with_pursuit = (has_missile_to_fire && is_enemy_in_wez && !is_at_desired_range && has_time_to_close_in);
    const bool within_trade_fire_cap = (own.picture.range_3d_nm <= cfg.trade_fire_max_range_nm);
    const bool should_fire_at_last_window = (cfg.allow_early_trade_shot && within_trade_fire_cap
                                             && has_missile_to_fire && is_enemy_in_wez && can_support_if_fire_now);

    if (is_threat_gone)
    {
        return {TradeAction::ThreatGone, "tehdit etkisiz kaldi"};
    }
    if (is_escape_required_now)
    {
        return {TradeAction::ColdDefend, is_threat_pitbull ? "tehdit pitbull: kac" : "kacis ani geldi: kac"};
    }
    if (has_catching_pitbull_missile)
    {
        return crank_defends
            ? Decision<TradeAction, TradeManeuver>{TradeAction::KeepTrading, "pitbull fuzem yetisiyor, crank savunuyor", TradeManeuver::Crank}
            : Decision<TradeAction, TradeManeuver>{TradeAction::ColdDefend, "pitbull fuzem yetisiyor, crank savunmuyor: kac"};
    }
    if (should_fire_at_desired_range && is_nose_in_fire_limit)
    {
        return {TradeAction::FireAndSupportWithThreat, "istedigim menzildeyim: ates"};
    }
    if (should_fire_at_desired_range)
    {
        return {TradeAction::KeepTrading, "istedigim menzildeyim: atis icin burun ceviriyorum", TradeManeuver::TurnToFire};
    }
    if (should_close_in_with_pursuit)
    {
        return {TradeAction::KeepTrading, "zaman payim var: atis menziline yaklasiyorum", TradeManeuver::PurePursuit};
    }
    if (should_drain_with_crank)
    {
        return {TradeAction::KeepTrading, "uzaktayim, crank tehdidi sonumluyor", TradeManeuver::Crank};
    }
    if (should_fire_at_last_window && is_nose_in_fire_limit)
    {
        return {TradeAction::FireAndSupportWithThreat, "son guvenli pencere: ates"};
    }
    if (should_fire_at_last_window)
    {
        return {TradeAction::KeepTrading, "son guvenli pencere: atis icin burun ceviriyorum", TradeManeuver::TurnToFire};
    }
    if (crank_defends)
    {
        return {TradeAction::KeepTrading, "atis penceresi yok, crank savunuyor", TradeManeuver::Crank};
    }
    return {TradeAction::ColdDefend, "savunamiyorum: kac"};
}

// ========================================================================================================
// COLD DEFEND  —  Out→Drag ya da 2 kademeli Notch→Out→Drag
// ========================================================================================================

Decision<ColdDefenseAction> decide::keep_cold_defending(const Aircraft& own, bool is_out_turn_done, double cold_defend_elapsed_s)
{
    const PilotConfig& cfg = own.config;
    if (!condition::has_active_threat(own, engagement::crank_ata_deg(own)))
    {
        return {ColdDefenseAction::EndDefense, "tehdit kalmadi"};
    }

    // 2 kademeli savunma (flank_notcher): önce Notch (90° beam) dener; süre dolunca veya tehdit fazla yaklaşınca Out → Drag'e geçer
    if (cfg.defense_style == DefenseStyle::NotchThenDrag && !is_out_turn_done && cfg.notch_max_s > 0.0)
    {
        const Missile* threat = own.picture.threat;
        const bool threat_far_enough_for_notch = (threat != nullptr && threat->target.range_nm > cfg.notch_min_threat_range_nm);
        if (cold_defend_elapsed_s < cfg.notch_max_s && threat_far_enough_for_notch)
        {
            return {ColdDefenseAction::Notch, "kademe 1 savunma: notch (90 deg)"};
        }
    }

    if (!is_out_turn_done)
    {
        return {ColdDefenseAction::KeepRunning, "ilk kacis donusu: out"};
    }
    return {ColdDefenseAction::Drag, "tehdit suruyor: drag ile kacmaya devam"};
}

// ========================================================================================================
// CHASE  —  Düşman cold: kovala, saldırı R_cold'a girince at, dönerse Commit'e geç
// ========================================================================================================

Decision<ChaseAction, ApproachMethod> decide::keep_chasing(const Aircraft& own)
{
    const PilotConfig& cfg = own.config;
    if (own.weapons.missiles_left() == 0)
    {
        return {ChaseAction::GiveUp, "kovalamada fuzem kalmadi", ApproachMethod::PurePursuit};
    }
    if (!condition::enemy_cold(own))
    {
        return {ChaseAction::EnemyTurnedHot, "dusman dondu: tekrar angajman", ApproachMethod::PurePursuit};
    }
    if (condition::enemy_in_my_r_cold(own) && condition::in_fire_ata_limit(own, cfg.firing_ata_limit_deg))
    {
        return {ChaseAction::FireAndSupport, "kovalamada saldiri R_cold icindeyim: ates", ApproachMethod::PurePursuit};
    }
    const double off_r_cold = (own.weapons.offensive_r_cold_nm > 0.0) ? own.weapons.offensive_r_cold_nm : own.weapons.r_cold_nm;
    const bool enemy_running_away_too_fast = (own.picture.closure_kt < cfg.chase_giveup_sep_kt
                                              && own.picture.range_3d_nm > off_r_cold + 4.0);
    if (own.picture.range_3d_nm > cfg.chase_max_range_nm || enemy_running_away_too_fast)
    {
        return {ChaseAction::GiveUp, "dusman yakalanamiyor: kovalamayi birak", ApproachMethod::PurePursuit};
    }
    return {ChaseAction::KeepChasing, "dusman cold: yakalamaya devam", ApproachMethod::LeadPursuit};
}

// ========================================================================================================
// REASSESS  —  angajman ortası, out sonrası, savunma sonrası, düşman cold
// ========================================================================================================

Decision<AfterMyMissileAction> decide::next_after_my_missile(const Aircraft& own, bool snap_mode)
{
    const PilotConfig& cfg = own.config;
    const bool double_shooting = (cfg.double_shooting || snap_mode);
    const Missile* my_missile = own.weapons.active_missile();

    const bool is_enemy_hit = (own.picture.enemy_health <= 0.0);
    const bool has_catching_pitbull_missile = (my_missile != nullptr && my_missile->target.is_pitbull
                                               && my_missile->target.catch_margin_nm >= -cfg.catch_shortfall_tol_nm);
    const bool has_missile_to_fire = (own.weapons.missiles_left() > 0);
    const bool is_enemy_cold = condition::enemy_cold(own);
    const bool is_in_dor = (own.picture.range_3d_nm <= own.picture.dor_nm + cfg.dor_exit_offset_nm);
    const bool can_reengage_front = (own.weapons.msr_nm.has_value() && !condition::enemy_in_my_msr(own));

    if (is_enemy_hit)
    {
        return {AfterMyMissileAction::Abort, "dusman vuruldu"};
    }
    if (has_catching_pitbull_missile && double_shooting && has_missile_to_fire && !is_enemy_cold && can_reengage_front)
    {
        return {AfterMyMissileAction::Reengage, "cift atis: pitbull fuzem yetisiyor, ikinciyi atiyorum"};
    }
    if (has_catching_pitbull_missile && !is_in_dor)
    {
        return {AfterMyMissileAction::Watch, "pitbull fuzem yetisiyor: crank ile izliyorum"};
    }
    if (has_catching_pitbull_missile)
    {
        return {AfterMyMissileAction::Out, "pitbull fuzem yetisiyor, DOR icindeyim: out"};
    }
    if (!has_missile_to_fire)
    {
        return {AfterMyMissileAction::Abort, "atacak fuzem kalmadi"};
    }
    if (is_enemy_cold)
    {
        if (cfg.enable_chase)
        {
            return {AfterMyMissileAction::EnemyCold, "dusman cold: kovalama degerlendirmesi"};
        }
        return {AfterMyMissileAction::Reengage, "dusman cold: baski icin yaklasiyorum"};
    }
    if (can_reengage_front)
    {
        return {AfterMyMissileAction::Reengage, "dusman hot, MSR disindayim: tekrar angajman"};
    }
    return {AfterMyMissileAction::Out, "dusman hot, MSR icindeyim: out"};
}

Decision<AfterOutAction> decide::recommit_or_leave(const Aircraft& own, double wait_elapsed_s)
{
    const PilotConfig& cfg = own.config;
    const bool is_waiting_for_drr = (!cfg.recommit_on_mrr_immediately
                                     && !condition::enemy_cold(own)
                                     && wait_elapsed_s < cfg.drr_wait_max_s);
    const char* recommit_reason = condition::beyond_drr(own) ? "DRR disindayim: recommit" : "MRR disindayim: recommit";

    if (own.weapons.missiles_left() == 0)
    {
        return {AfterOutAction::Abort, "atacak fuzem kalmadi"};
    }
    if (condition::has_active_threat(own, 0.0, cfg.escape_safety_nm))
    {
        return {AfterOutAction::Wait, "tehdit hot'ta yetisebilir: acilmaya devam"};
    }
    if (own.picture.range_3d_nm > own.profile.radar_range_nm)
    {
        return {AfterOutAction::Abort, "dusman radar menzilimin disinda: temas kayboldu"};
    }
    if (!is_ready_to_recommit_range(own, wait_elapsed_s))
    {
        return {AfterOutAction::Wait, is_waiting_for_drr ? "DRR icindeyim: acilmaya devam" : "MRR icindeyim: acilmaya devam"};
    }
    return {AfterOutAction::Recommit, recommit_reason};
}

Decision<AfterDefenseAction> decide::next_after_defence(const Aircraft& own, double wait_elapsed_s)
{
    const PilotConfig& cfg = own.config;
    const Missile* my_missile = own.weapons.active_missile();

    const bool is_enemy_hit = (own.picture.enemy_health <= 0.0);
    const bool has_catching_pitbull_missile = (my_missile != nullptr && my_missile->target.is_pitbull
                                               && my_missile->target.catch_margin_nm >= -cfg.catch_shortfall_tol_nm);
    const bool is_waiting_for_drr = (!cfg.recommit_on_mrr_immediately
                                     && !condition::enemy_cold(own)
                                     && wait_elapsed_s < cfg.drr_wait_max_s);
    const char* recommit_reason = condition::beyond_drr(own) ? "DRR disindayim: recommit" : "MRR disindayim: recommit";

    if (is_enemy_hit)
    {
        return {AfterDefenseAction::Abort, "dusman vuruldu"};
    }
    if (own.weapons.missiles_left() == 0)
    {
        return {AfterDefenseAction::Abort, "atacak fuzem kalmadi"};
    }
    if (has_catching_pitbull_missile)
    {
        return {AfterDefenseAction::KeepRunning, "pitbull fuzem yetisiyor: sonucu bekliyorum"};
    }
    if (!is_ready_to_recommit_range(own, wait_elapsed_s))
    {
        return {AfterDefenseAction::KeepRunning, is_waiting_for_drr ? "DRR icindeyim: acilmaya devam" : "MRR icindeyim: acilmaya devam"};
    }
    if (condition::has_active_threat(own, 0.0, cfg.escape_safety_nm))
    {
        return {AfterDefenseAction::KeepRunning, "tehdit hot'ta yetisebilir: acilmaya devam"};
    }
    return {AfterDefenseAction::Recommit, recommit_reason};
}

Decision<RefireAction> decide::refire_timing(const Aircraft& own)
{
    if (own.weapons.missiles_left() > 0 && condition::in_desired_fire_range_for_pilot(own, false))
    {
        return {RefireAction::Fire, "tekrar atis bandinda"};
    }
    return {RefireAction::HoldFire, "tekrar atis bekleniyor"};
}

Decision<EnemyColdAction> decide::chase_or_let_go(const Aircraft& own)
{
    const PilotConfig& cfg = own.config;
    if (cfg.enable_chase && own.weapons.missiles_left() > 0 && own.picture.range_3d_nm <= cfg.chase_max_range_nm)
    {
        return {EnemyColdAction::Chase, "dusman cold ve menzilde: kovala"};
    }
    return {EnemyColdAction::Abort, "kovalamaya degmez"};
}
