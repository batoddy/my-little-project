#include "control/fsm/otopilot_fsm.hpp"

#include <algorithm>
#include <cmath>

#include "calculations/engagement.hpp"
#include "calculations/trade.hpp"
#include "control/conditions.hpp"

void OtopilotFSM::reset()
{
    state_ = OtopilotState::Commit;
    support_exit_ = SupportExit::Dor;
    recommit_wait_start_s_.reset();
    support_start_s_.reset();
    last_s_crank_flip_s_.reset();
    cold_defend_start_s_.reset();
    cold_defend_out_done_ = false;
    snap_mode_active_ = false;
    pumped_this_cycle_ = false;
    transitioned_this_step_ = false;
}

void OtopilotFSM::step(Aircraft& own, double sim_time_s)
{
    transitioned_this_step_ = false;
    if (state_ != OtopilotState::Abort)
    {
        check_mar_escape(own);
    }
    check_threat(own);

    const bool is_waiting_recommit = (state_ == OtopilotState::ReassessAfterOut || state_ == OtopilotState::ReassessAfterDefence);
    if (!is_waiting_recommit)
    {
        recommit_wait_start_s_.reset();
    }
    const bool is_supporting_state = (state_ == OtopilotState::Support || state_ == OtopilotState::Support_w_Threat);
    if (!is_supporting_state)
    {
        support_start_s_.reset();
        last_s_crank_flip_s_.reset();
    }
    if (state_ != OtopilotState::ColdDefend)
    {
        cold_defend_out_done_ = false;
        cold_defend_start_s_.reset();
    }

    switch (state_)
    {
    case OtopilotState::Commit: step_commit(own); break;
    case OtopilotState::Support: step_support(own, sim_time_s); break;
    case OtopilotState::Support_w_Threat: step_support_w_threat(own, sim_time_s); break;
    case OtopilotState::Trade: step_trade(own); break;
    case OtopilotState::ColdDefend: step_cold_defend(own, sim_time_s); break;
    case OtopilotState::Out: step_out(own); break;
    case OtopilotState::Chase: step_chase(own); break;
    case OtopilotState::Recommit: step_recommit(own); break;
    case OtopilotState::ReassessMidEngagement: step_reassess_mid_engagement(own); break;
    case OtopilotState::ReassessAfterOut: step_reassess_after_out(own, sim_time_s); break;
    case OtopilotState::ReassessAfterDefence: step_reassess_after_defence(own, sim_time_s); break;
    case OtopilotState::ReassessEnemyCold: step_reassess_enemy_cold(own); break;
    case OtopilotState::Abort: step_abort(own); break;
    }
    own.state = state_name(state_);
}

void OtopilotFSM::maybe_flip_s_crank(const Aircraft& own, double sim_time_s)
{
    const double period_s = own.config.s_crank_period_s;
    if (period_s <= 0.0)
    {
        return;
    }
    if (!last_s_crank_flip_s_)
    {
        last_s_crank_flip_s_ = sim_time_s;
        return;
    }
    if ((sim_time_s - *last_s_crank_flip_s_) >= period_s)
    {
        maneuvers_.crank.flip_side();
        last_s_crank_flip_s_ = sim_time_s;
    }
}

void OtopilotFSM::step_commit(Aircraft& own)
{
    const Decision<FireAction, ApproachMethod> decision = decide::fire_timing(own, snap_mode_active_);

    switch (decision.choice)
    {
    case FireAction::HoldFire:
        fly_approach(own, decision.method);
        record_keep(own, " COMMIT: YAKLAS", decision.reason);
        break;

    case FireAction::FireAndSupportDor:
        support_exit_ = SupportExit::Dor;
        go_to(own, OtopilotState::Support, " COMMIT -> FIRE & SUPPORT (DOR)", decision.reason);
        own.weapons.fire();
        break;

    case FireAction::FireAndSupportMar:
        support_exit_ = SupportExit::Mar;
        go_to(own, OtopilotState::Support, " COMMIT -> FIRE & SUPPORT (MAR)", decision.reason);
        own.weapons.fire();
        break;

    case FireAction::Out:
        go_to(own, OtopilotState::Out, " COMMIT -> OUT", decision.reason);
        break;

    case FireAction::ReassessMidEngagement:
        go_to(own, OtopilotState::ReassessMidEngagement, " COMMIT -> REASSESS_MID_ENGAGEMENT", decision.reason);
        break;
    }
}

void OtopilotFSM::step_support(Aircraft& own, double sim_time_s)
{
    if (!support_start_s_)
    {
        support_start_s_ = sim_time_s;
    }
    maybe_flip_s_crank(own, sim_time_s);
    maneuvers_.fly(own, maneuvers_.crank);

    const double elapsed_s = sim_time_s - *support_start_s_;
    const Decision<SupportAction> decision = decide::when_to_stop_support(own, support_exit_, elapsed_s, snap_mode_active_);

    switch (decision.choice)
    {
    case SupportAction::KeepSupporting:
        record_keep(own, " SUPPORT: DESTEGE DEVAM", decision.reason);
        break;

    case SupportAction::Out:
        if (own.config.snap_after_pump)
        {
            pumped_this_cycle_ = !snap_mode_active_;
            snap_mode_active_ = false;
        }
        go_to(own, OtopilotState::Out, " SUPPORT -> OUT", decision.reason);
        break;

    case SupportAction::ReassessMidEngagement:
        go_to(own, OtopilotState::ReassessMidEngagement, " SUPPORT -> REASSESS_MID_ENGAGEMENT", decision.reason);
        break;
    }
}

void OtopilotFSM::step_support_w_threat(Aircraft& own, double sim_time_s)
{
    if (!support_start_s_)
    {
        support_start_s_ = sim_time_s;
    }
    maybe_flip_s_crank(own, sim_time_s);
    maneuvers_.fly(own, maneuvers_.crank);

    const double elapsed_s = sim_time_s - *support_start_s_;
    const Decision<SupportWithThreatAction> decision = decide::when_to_stop_support_with_threat(own, elapsed_s, snap_mode_active_);

    switch (decision.choice)
    {
    case SupportWithThreatAction::KeepSupporting:
        record_keep(own, " SUPPORT_W_THREAT: DESTEGE DEVAM", decision.reason);
        break;

    case SupportWithThreatAction::Support:
        go_to(own, OtopilotState::Support, " SUPPORT_W_THREAT -> SUPPORT", decision.reason);
        break;

    case SupportWithThreatAction::ReassessMidEngagement:
        go_to(own, OtopilotState::ReassessMidEngagement, " SUPPORT_W_THREAT -> REASSESS_MID_ENGAGEMENT", decision.reason);
        break;

    case SupportWithThreatAction::ColdDefend:
        if (own.config.snap_after_pump)
        {
            pumped_this_cycle_ = !snap_mode_active_;
            snap_mode_active_ = false;
        }
        go_to(own, OtopilotState::ColdDefend, " SUPPORT_W_THREAT -> COLD_DEFEND", decision.reason);
        break;
    }
}

void OtopilotFSM::step_trade(Aircraft& own)
{
    const Decision<TradeAction, TradeManeuver> decision = decide::trade_decision(own, snap_mode_active_);

    switch (decision.choice)
    {
    case TradeAction::KeepTrading:
        if (decision.method == TradeManeuver::Crank)
        {
            maneuvers_.fly(own, maneuvers_.crank);
            record_keep(own, " TRADE: CRANK", decision.reason);
        }
        else if (decision.method == TradeManeuver::TurnToFire)
        {
            fly_approach(own, ApproachMethod::PurePursuit, own.config.combat_throttle);
            record_keep(own, " TRADE: TURN TO FIRE", decision.reason);
        }
        else
        {
            fly_approach(own, ApproachMethod::PurePursuit, own.config.combat_throttle);
            record_keep(own, " TRADE: PURE PURSUIT", decision.reason);
        }
        break;

    case TradeAction::FireAndSupportWithThreat:
        support_exit_ = (!condition::enemy_cold(own) && (own.weapons.enemy_in_tr || snap_mode_active_))
            ? SupportExit::Mar
            : SupportExit::Dor;
        go_to(own, OtopilotState::Support_w_Threat, " TRADE -> FIRE & SUPPORT_W_THREAT", decision.reason);
        own.weapons.fire();
        break;

    case TradeAction::ColdDefend:
        if (own.config.snap_after_pump)
        {
            pumped_this_cycle_ = !snap_mode_active_;
            snap_mode_active_ = false;
        }
        go_to(own, OtopilotState::ColdDefend, " TRADE -> COLD_DEFEND", decision.reason);
        break;

    case TradeAction::ThreatGone:
        go_to(own, OtopilotState::ReassessMidEngagement, " TRADE -> REASSESS_MID_ENGAGEMENT", decision.reason);
        break;
    }
}

void OtopilotFSM::step_cold_defend(Aircraft& own, double sim_time_s)
{
    if (!cold_defend_start_s_)
    {
        cold_defend_start_s_ = sim_time_s;
    }
    if (maneuvers_.out.status(own) == ManeuverStatus::Done)
    {
        cold_defend_out_done_ = true;
    }

    const double elapsed_s = sim_time_s - *cold_defend_start_s_;
    const Decision<ColdDefenseAction> decision = decide::keep_cold_defending(own, cold_defend_out_done_, elapsed_s);

    switch (decision.choice)
    {
    case ColdDefenseAction::KeepRunning:
        maneuvers_.fly(own, maneuvers_.out);
        record_keep(own, " COLD_DEFEND: KAC", decision.reason);
        break;

    case ColdDefenseAction::Drag:
        maneuvers_.fly(own, maneuvers_.drag);
        record_keep(own, " COLD_DEFEND: DRAG", decision.reason);
        break;

    case ColdDefenseAction::Notch:
        maneuvers_.fly(own, maneuvers_.notch);
        record_keep(own, " COLD_DEFEND: NOTCH", decision.reason);
        break;

    case ColdDefenseAction::EndDefense:
        // Eğer Notch sırasında tehdit 180° dönmeden bittiyse doğrudan ReassessMidEngagement'a geç (hızlı karşı saldırı!)
        if (!cold_defend_out_done_ && own.config.defense_style == DefenseStyle::NotchThenDrag)
        {
            go_to(own, OtopilotState::ReassessMidEngagement, " COLD_DEFEND (NOTCH) -> REASSESS_MID", decision.reason);
        }
        else
        {
            go_to(own, OtopilotState::ReassessAfterDefence, " COLD_DEFEND -> REASSESS_AFTER_DEFENCE", decision.reason);
        }
        break;
    }
}

void OtopilotFSM::step_out(Aircraft& own)
{
    maneuvers_.fly(own, maneuvers_.out);
    const bool turn_done = (maneuvers_.out.status(own) == ManeuverStatus::Done);

    if (turn_done && condition::has_active_threat(own, engagement::crank_ata_deg(own)))
    {
        go_to(own, OtopilotState::ColdDefend, " OUT -> COLD_DEFEND", "out bitti, tehdit suruyor");
    }
    else if (turn_done)
    {
        go_to(own, OtopilotState::ReassessAfterOut, " OUT -> REASSESS_AFTER_OUT", "out bitti");
    }
}

void OtopilotFSM::step_chase(Aircraft& own)
{
    const Decision<ChaseAction, ApproachMethod> decision = decide::keep_chasing(own);

    switch (decision.choice)
    {
    case ChaseAction::KeepChasing:
        fly_approach(own, decision.method, own.config.combat_throttle);
        record_keep(own, " CHASE: KOVALA", decision.reason);
        break;

    case ChaseAction::FireAndSupport:
        support_exit_ = SupportExit::Dor;
        go_to(own, OtopilotState::Support, " CHASE -> FIRE & SUPPORT", decision.reason);
        own.weapons.fire();
        break;

    case ChaseAction::EnemyTurnedHot:
        go_to(own, OtopilotState::Commit, " CHASE -> COMMIT", decision.reason);
        break;

    case ChaseAction::GiveUp:
        if (own.weapons.missiles_left() == 0)
        {
            go_to(own, OtopilotState::Abort, " CHASE -> ABORT", decision.reason);
        }
        else
        {
            go_to(own, OtopilotState::Commit, " CHASE -> COMMIT", decision.reason);
        }
        break;
    }
}

void OtopilotFSM::step_recommit(Aircraft& own)
{
    maneuvers_.fly(own, maneuvers_.recommit);
    if (maneuvers_.recommit.status(own) == ManeuverStatus::Done)
    {
        if (own.config.snap_after_pump && pumped_this_cycle_)
        {
            snap_mode_active_ = true;
            pumped_this_cycle_ = false;
        }
        go_to(own, OtopilotState::Commit, " RECOMMIT -> COMMIT",
              snap_mode_active_ ? "recommit bitti: SNAPSHOT saldirisi" : "recommit donusu bitti");
    }
}

// ===================================== REASSESS ==================================================================

void OtopilotFSM::step_reassess_mid_engagement(Aircraft& own)
{
    const Decision<AfterMyMissileAction> decision = decide::next_after_my_missile(own, snap_mode_active_);
    if (decision.choice == AfterMyMissileAction::Watch)
    {
        maneuvers_.fly(own, maneuvers_.crank);
    }
    else
    {
        maneuvers_.fly(own, maneuvers_.hold);
    }

    switch (decision.choice)
    {
    case AfterMyMissileAction::Watch:
        record_keep(own, " REASSESS_MID_ENGAGEMENT: IZLE (CRANK)", decision.reason);
        break;

    case AfterMyMissileAction::Reengage:
        go_to(own, OtopilotState::Commit, " REASSESS_MID_ENGAGEMENT -> COMMIT", decision.reason);
        break;

    case AfterMyMissileAction::Out:
        go_to(own, OtopilotState::Out, " REASSESS_MID_ENGAGEMENT -> OUT", decision.reason);
        break;

    case AfterMyMissileAction::EnemyCold:
        go_to(own, OtopilotState::ReassessEnemyCold, " REASSESS_MID_ENGAGEMENT -> REASSESS_ENEMY_COLD", decision.reason);
        break;

    case AfterMyMissileAction::Abort:
        go_to(own, OtopilotState::Abort, " REASSESS_MID_ENGAGEMENT -> ABORT", decision.reason);
        break;
    }
}

void OtopilotFSM::step_reassess_after_out(Aircraft& own, double sim_time_s)
{
    maneuvers_.fly(own, maneuvers_.out);
    if (!recommit_wait_start_s_)
    {
        recommit_wait_start_s_ = sim_time_s;
    }
    const double wait_elapsed_s = sim_time_s - *recommit_wait_start_s_;
    const Decision<AfterOutAction> decision = decide::recommit_or_leave(own, wait_elapsed_s);
    switch (decision.choice)
    {
    case AfterOutAction::Wait:
        record_keep(own, " REASSESS_AFTER_OUT: BEKLE", decision.reason);
        break;

    case AfterOutAction::Recommit:
        go_to(own, OtopilotState::Recommit, " REASSESS_AFTER_OUT -> RECOMMIT", decision.reason);
        break;

    case AfterOutAction::Abort:
        go_to(own, OtopilotState::Abort, " REASSESS_AFTER_OUT -> ABORT", decision.reason);
        break;
    }
}

void OtopilotFSM::step_reassess_after_defence(Aircraft& own, double sim_time_s)
{
    maneuvers_.fly(own, maneuvers_.out);
    if (!recommit_wait_start_s_)
    {
        recommit_wait_start_s_ = sim_time_s;
    }
    const double wait_elapsed_s = sim_time_s - *recommit_wait_start_s_;
    const Decision<AfterDefenseAction> decision = decide::next_after_defence(own, wait_elapsed_s);

    switch (decision.choice)
    {
    case AfterDefenseAction::KeepRunning:
        record_keep(own, " REASSESS_AFTER_DEFENCE: ACILMAYA DEVAM", decision.reason);
        break;

    case AfterDefenseAction::Recommit:
        go_to(own, OtopilotState::Recommit, " REASSESS_AFTER_DEFENCE -> RECOMMIT", decision.reason);
        break;

    case AfterDefenseAction::Abort:
        go_to(own, OtopilotState::Abort, " REASSESS_AFTER_DEFENCE -> ABORT", decision.reason);
        break;
    }
}

void OtopilotFSM::step_reassess_enemy_cold(Aircraft& own)
{
    maneuvers_.fly(own, maneuvers_.hold);
    const Decision<EnemyColdAction> decision = decide::chase_or_let_go(own);
    switch (decision.choice)
    {
    case EnemyColdAction::Chase:
        go_to(own, OtopilotState::Chase, " REASSESS_ENEMY_COLD -> CHASE", decision.reason);
        break;

    case EnemyColdAction::Abort:
        if (own.weapons.missiles_left() == 0)
        {
            go_to(own, OtopilotState::Abort, " REASSESS_ENEMY_COLD -> ABORT", decision.reason);
        }
        else
        {
            go_to(own, OtopilotState::Commit, " REASSESS_ENEMY_COLD -> COMMIT", decision.reason);
        }
        break;
    }
}

// ===================================== KESİNTİLER =================================================================

void OtopilotFSM::check_mar_escape(Aircraft& own)
{
    // Zaten kaçıyorsak/açılıyorsak kesinti yapma (kalıcı Abort yerine Out'a çıkar, sonra MRR/DRR'den recommit edebilir!)
    const bool already_escaping = (state_ == OtopilotState::Out
                                   || state_ == OtopilotState::ColdDefend
                                   || state_ == OtopilotState::ReassessAfterOut
                                   || state_ == OtopilotState::ReassessAfterDefence
                                   || state_ == OtopilotState::Abort);
    if (already_escaping)
    {
        return;
    }

    const Decision<AbortDecision> decision = decide::is_abort_needed(own);
    if (decision.choice == AbortDecision::EscapeOut)
    {
        if (condition::has_active_threat(own, engagement::crank_ata_deg(own)))
        {
            go_to(own, OtopilotState::ColdDefend, " -> COLD_DEFEND", decision.reason);
        }
        else
        {
            go_to(own, OtopilotState::Out, " -> OUT", decision.reason);
        }
    }
    else if (decision.choice == AbortDecision::Abort)
    {
        go_to(own, OtopilotState::Abort, " -> ABORT", decision.reason);
    }
}

void OtopilotFSM::check_threat(Aircraft& own)
{
    const bool uninterruptible = (state_ == OtopilotState::Out || state_ == OtopilotState::Abort
                               || state_ == OtopilotState::ColdDefend || state_ == OtopilotState::Trade
                               || state_ == OtopilotState::Support_w_Threat);
    const bool is_flying_hot = (state_ == OtopilotState::Commit || state_ == OtopilotState::Chase
                             || state_ == OtopilotState::Recommit);
    const double threat_check_ata_deg = is_flying_hot ? 0.0 : engagement::crank_ata_deg(own);
    const bool has_threat = condition::has_active_threat(own, threat_check_ata_deg);

    if (!uninterruptible && has_threat)
    {
        const PilotConfig& cfg = own.config;
        const double eff_safety = snap_mode_active_ ? cfg.snap_escape_safety_nm : cfg.escape_safety_nm;
        const bool crank_defends = (!condition::has_active_threat(own, engagement::crank_ata_deg(own), eff_safety));
        const bool is_break_time_passed = (!crank_defends && !trade::latest_break_time_left_s(own, eff_safety));
        if (is_break_time_passed)
        {
            go_to(own, OtopilotState::ColdDefend, " -> COLD_DEFEND", "kacis ani geldi: kac");
        }
        else if (condition::supporting(own, cfg.catch_shortfall_tol_nm))
        {
            go_to(own, OtopilotState::Support_w_Threat, " -> SUPPORT_W_THREAT", "desteklerken bana tehlikeli fuze geliyor");
        }
        else
        {
            go_to(own, OtopilotState::Trade, " -> TRADE", "bana tehlikeli fuze geliyor");
        }
    }
}

void OtopilotFSM::step_abort(Aircraft& own)
{
    maneuvers_.fly(own, maneuvers_.out);
}

// ===================================== ORTAK ======================================================================

void OtopilotFSM::fly_approach(Aircraft& own, ApproachMethod method, double throttle_override)
{
    const double cruise_thr = (throttle_override >= 0.0)
        ? std::min(throttle_override, own.config.max_throttle)
        : std::min(own.config.cruise_throttle, own.config.max_throttle);
    const double side_sign = (own.config.preferred_side < 0) ? -1.0 : 1.0;
    const ManeuverSide offset_side = (own.config.preferred_side < 0) ? ManeuverSide::Left : ManeuverSide::Right;

    switch (method)
    {
    case ApproachMethod::PurePursuit:
        maneuvers_.pursuit.set(PursuitMode::Pure, cruise_thr);
        maneuvers_.fly(own, maneuvers_.pursuit);
        break;

    case ApproachMethod::LeadPursuit:
        maneuvers_.pursuit.set(PursuitMode::Lead, cruise_thr);
        maneuvers_.fly(own, maneuvers_.pursuit);
        break;

    case ApproachMethod::LagPursuit:
        maneuvers_.pursuit.set(PursuitMode::Lag, cruise_thr);
        maneuvers_.fly(own, maneuvers_.pursuit);
        break;

    case ApproachMethod::CollisionPursuit:
        maneuvers_.pursuit.set(PursuitMode::Collision, cruise_thr);
        maneuvers_.fly(own, maneuvers_.pursuit);
        break;

    case ApproachMethod::Offset:
    {
        const double angle = (own.config.approach_angle_deg > 0.0) ? own.config.approach_angle_deg : 28.0;
        maneuvers_.offset.set(angle, offset_side);
        maneuvers_.fly(own, maneuvers_.offset);
        break;
    }

    case ApproachMethod::Flank:
    {
        const double angle = (own.config.approach_angle_deg > 0.0) ? own.config.approach_angle_deg : 40.0;
        maneuvers_.flank.set(side_sign * angle);
        maneuvers_.fly(own, maneuvers_.flank);
        break;
    }
    }
}

void OtopilotFSM::go_to(OtopilotState next)
{
    state_ = next;
}

void OtopilotFSM::go_to(Aircraft& own, OtopilotState next, const char* text, const char* reason)
{
    const std::string earlier_decisions = transitioned_this_step_ ? own.decision + " | " : "";
    record(own, text, reason);
    own.decision = earlier_decisions + own.decision;
    state_ = next;
    transitioned_this_step_ = true;
}

void OtopilotFSM::record(Aircraft& own, const char* text, const char* reason) const
{
    own.decision = std::string(text) + " — " + "(" + reason + ")";
}

void OtopilotFSM::record_keep(Aircraft& own, const char* text, const char* reason) const
{
    if (!transitioned_this_step_)
    {
        record(own, text, reason);
    }
}
