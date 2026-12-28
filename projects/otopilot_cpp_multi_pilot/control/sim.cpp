#include "control/sim.hpp"

#include <iostream>

#include "io/command_writer.hpp"
#include "io/roles.hpp"
#include "io/state_reader.hpp"

Sim::Sim()
    : fighter_config_(pilot_presets::make("standart_skate", true, 0, 0.0))
{
}

void Sim::set_pilot_config(const PilotConfig& config)
{
    fighter_config_ = config;
    if (!world_.fighter.id.empty())
    {
        pilot_presets::apply_to_aircraft(world_.fighter, fighter_config_);
        pilot_presets::apply_to_aircraft(world_.hostile, pilot_presets::make("standart_skate", fighter_config_.is_2d_mode, 0, 0.0));
    }
}

Message Sim::start(const Message& hello, const std::string& aircraft_id)
{
    StateReader::read_hello(hello.data, aircraft_id, world_);
    otopilot_fighter_.reset();
    otopilot_hostile_.reset();

    pilot_presets::apply_to_aircraft(world_.fighter, fighter_config_);
    // Düşmanın tahmini MAR/NEZ hesapları aynı 2D/3D fizik zarfında tutarlı olsun
    pilot_presets::apply_to_aircraft(world_.hostile, pilot_presets::make("standart_skate", fighter_config_.is_2d_mode, 0, 0.0));

    return CommandWriter::write_hello_ack(hello.tick, world_);
}

Message Sim::step(const Message& state)
{
    StateReader::read_world(state.data, world_);
    world_.update();

    world_.fighter.weapons.has_launch_order = false;
    world_.hostile.weapons.has_launch_order = false;
    otopilot_fighter_.step(world_.fighter, world_.sim_time_s);
    if (!is_hostile_by_operator_)
    {
        otopilot_hostile_.step(world_.hostile, world_.sim_time_s);
    }
    step_operator(state);
    if (PRINT_LOG)
    {
        log_.print(world_);
    }

    return CommandWriter::write(state.tick, world_);
}

void Sim::set_hostile_by_operator(bool is_hostile_by_operator)
{
    is_hostile_by_operator_ = is_hostile_by_operator;
}

void Sim::step_operator(const Message& state)
{
    if (is_hostile_by_operator_)
    {
        StateReader::read_operator(state.data, HOSTILE_ID, hostile_order_);
        if (!hostile_order_.is_present && !warned_missing_order_)
        {
            std::cerr << "Uyari: state'te operator alani yok (sim --live degil); red Hold'da kalir.\n";
            warned_missing_order_ = true;
        }
        operator_hostile_.step(world_.hostile, hostile_order_);
    }
}
