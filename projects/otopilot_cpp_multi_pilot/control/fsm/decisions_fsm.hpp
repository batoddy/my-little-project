#pragma once

#include "model/aircraft.hpp"

// Karar noktaları: otopilot hangi fazda olduğunu bilir, bu fonksiyonlar o fazda ne yapılacağını seçer.
// Her fonksiyon saf sorgudur: own (ve own.config) ile zamanlayıcıları okur, seçimi ve nedenini döndürür.
enum class NoMethod { None };

template <typename Choice, typename Method = NoMethod>
struct Decision
{
    Choice choice;
    const char* reason;
    Method method = Method{};
};

enum class ApproachMethod { PurePursuit, LeadPursuit, LagPursuit, CollisionPursuit, Offset, Flank };

enum class AfterMyMissileAction { Watch, Reengage, Out, EnemyCold, Abort };
enum class AfterOutAction { Wait, Recommit, Abort };
enum class AfterDefenseAction { KeepRunning, Recommit, Abort };
enum class RefireAction { HoldFire, Fire };
enum class EnemyColdAction { Chase, Abort };
enum class AbortDecision { KeepEngaging, EscapeOut, Abort };
enum class SupportExit { Dor, Mar };
enum class FireAction { HoldFire, FireAndSupportDor, FireAndSupportMar, Out, ReassessMidEngagement };
enum class SupportAction { KeepSupporting, Out, ReassessMidEngagement };
enum class SupportWithThreatAction { KeepSupporting, Support, ReassessMidEngagement, ColdDefend };
enum class TradeAction { KeepTrading, FireAndSupportWithThreat, ColdDefend, ThreatGone };
enum class TradeManeuver { PurePursuit, Crank, TurnToFire };
enum class ColdDefenseAction { KeepRunning, Drag, Notch, EndDefense };
enum class ChaseAction { KeepChasing, FireAndSupport, EnemyTurnedHot, GiveUp };

namespace decide
{
    // Varsayılan referans sabitleri (pilotlar kendi değerlerini own.config içinden alır)
    inline constexpr double CATCH_SHORTFALL_TOLERANCE_NM = 0.5;
    inline constexpr double FIRE_OFFSET_NM = 1.0;
    inline constexpr double FIRING_ATA_LIMIT_DEG = 25.0;
    inline constexpr double MIN_FIRE_CATCH_MARGIN_NM = 1.0;
    inline constexpr double FIRE_SLACK_MIN_S = 3.0;
    inline constexpr double SUPPORT_MAR_MARGIN_NM = 1.0;
    inline constexpr double LATE_PITBULL_MARGIN_S = 5.0;
    inline constexpr double ESCAPE_SAFETY_NM = 1.0;
    inline constexpr double DRR_RECOMMIT_WAIT_MAX_S = 45.0;

    Decision<AbortDecision> is_abort_needed(const Aircraft& own);
    Decision<FireAction, ApproachMethod> fire_timing(const Aircraft& own, bool snap_mode = false);
    Decision<SupportAction> when_to_stop_support(const Aircraft& own, SupportExit exit_mode, double support_elapsed_s = 0.0, bool snap_mode = false);
    Decision<SupportWithThreatAction> when_to_stop_support_with_threat(const Aircraft& own, double support_elapsed_s = 0.0, bool snap_mode = false);
    Decision<AfterMyMissileAction> next_after_my_missile(const Aircraft& own, bool snap_mode = false);
    Decision<AfterOutAction> recommit_or_leave(const Aircraft& own, double wait_elapsed_s);
    Decision<AfterDefenseAction> next_after_defence(const Aircraft& own, double wait_elapsed_s);
    Decision<RefireAction> refire_timing(const Aircraft& own);
    Decision<EnemyColdAction> chase_or_let_go(const Aircraft& own);

    Decision<TradeAction, TradeManeuver> trade_decision(const Aircraft& own, bool snap_mode = false);
    Decision<ColdDefenseAction> keep_cold_defending(const Aircraft& own, bool is_out_turn_done, double cold_defend_elapsed_s = 0.0);
    Decision<ChaseAction, ApproachMethod> keep_chasing(const Aircraft& own);
}
