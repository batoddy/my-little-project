#pragma once

#include "control/fsm/otopilot_fsm.hpp"
#include "control/operator/operator_pilot.hpp"
#include "io/console_log.hpp"
#include "io/messages.hpp"
#include "model/pilot_config.hpp"
#include "model/world.hpp"

// Bir step: ölçümü okur, ortak hesapları günceller, otopilotu çalıştırır ve yönetilen uçağın (fighter) komut mesajını oluşturur.
class Sim
{
public:
    Sim();

    // Pilot tipi ve 2D/3D uçuş zarfı ayarı (start()'tan önce ya da sonra çağrılabilir).
    void set_pilot_config(const PilotConfig& config);
    const PilotConfig& pilot_config() const { return fighter_config_; }

    Message start(const Message& hello, const std::string& aircraft_id);
    Message step(const Message& state);

private:
    static constexpr bool PRINT_LOG = false;

    World world_;
    PilotConfig fighter_config_;

    OtopilotFSM otopilot_fighter_;
    OtopilotFSM otopilot_hostile_;

    ConsoleLog log_;

public:
    void set_hostile_by_operator(bool is_hostile_by_operator);

private:
    void step_operator(const Message& state);

    bool is_hostile_by_operator_ = false;
    OperatorPilot operator_hostile_;
    OperatorOrder hostile_order_;
    bool warned_missing_order_ = false;
};
