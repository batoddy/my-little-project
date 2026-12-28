#pragma once

#include <optional>

#include "control/fsm/decisions_fsm.hpp"
#include "control/maneuvers/maneuvers.hpp"
#include "control/fsm/otopilot_state.hpp"
#include "model/aircraft.hpp"

class OtopilotFSM
{
public:
    void step(Aircraft& own, double sim_time_s);   // yazdıkları: own.command, own.state, atış emri
    void reset();                                  // yeni bölüm başı için durum sıfırlama

private:
    void step_commit(Aircraft& own);
    void step_support(Aircraft& own, double sim_time_s);
    void step_support_w_threat(Aircraft& own, double sim_time_s);
    void step_trade(Aircraft& own);
    void step_cold_defend(Aircraft& own, double sim_time_s);
    void step_out(Aircraft& own);
    void step_chase(Aircraft& own);
    void step_recommit(Aircraft& own);
    void step_reassess_mid_engagement(Aircraft& own);
    void step_reassess_after_out(Aircraft& own, double sim_time_s);
    void step_reassess_after_defence(Aircraft& own, double sim_time_s);
    void step_reassess_enemy_cold(Aircraft& own);
    void step_abort(Aircraft& own);

    void check_mar_escape(Aircraft& own);   // MAR ihlalinde kalıcı Abort değil Out/ColdDefend kaçışı
    void check_threat(Aircraft& own);       // gelen tehdit kesintisi

    void fly_approach(Aircraft& own, ApproachMethod method, double throttle_override = -1.0);
    void maybe_flip_s_crank(const Aircraft& own, double sim_time_s);

    void go_to(OtopilotState next);
    void go_to(Aircraft& own, OtopilotState next, const char* text, const char* reason);
    void record(Aircraft& own, const char* text, const char* reason) const;
    void record_keep(Aircraft& own, const char* text, const char* reason) const;

    Maneuvers maneuvers_;
    OtopilotState state_ = OtopilotState::Commit;
    SupportExit support_exit_ = SupportExit::Dor;
    std::optional<double> recommit_wait_start_s_;
    std::optional<double> support_start_s_;
    std::optional<double> last_s_crank_flip_s_;
    std::optional<double> cold_defend_start_s_;
    bool cold_defend_out_done_ = false;
    bool snap_mode_active_ = false;          // tuzak_kacan: Pump→Recommit sonrası yakın Snapshot fazı
    bool pumped_this_cycle_ = false;         // tuzak_kacan: en az bir kez Pump/Out yaptı mı
    bool transitioned_this_step_ = false;
};
