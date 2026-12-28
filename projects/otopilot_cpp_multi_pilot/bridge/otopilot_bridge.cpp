#include "bridge/otopilot_bridge.hpp"

#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include "control/sim.hpp"
#include "io/messages.hpp"
#include "model/pilot_config.hpp"

struct OtopilotBridge
{
    Sim sim;
    std::string output;
    std::string error;
};

namespace
{
    const char* NO_BRIDGE = "Kopru yok (otp_create basarisiz ya da kopru kapatildi).";

    template <typename Body>
    int run_guarded(OtopilotBridge* bridge, Body body)
    {
        if (bridge == nullptr)
        {
            return OTP_ERROR;
        }
        try
        {
            body();
            bridge->error.clear();
            return OTP_OK;
        }
        catch (const std::exception& error)
        {
            bridge->error = error.what();
        }
        catch (...)
        {
            bridge->error = "Bilinmeyen C++ hatasi.";
        }
        return OTP_ERROR;
    }

    template <typename Pointer>
    void require(Pointer pointer, const char* name)
    {
        if (pointer == nullptr)
        {
            throw std::invalid_argument(std::string(name) + " verilmedi (nullptr).");
        }
    }
}

int otp_api_version()
{
    return OTP_API_VERSION;
}

OtopilotBridge* otp_create()
{
    return new (std::nothrow) OtopilotBridge();
}

void otp_destroy(OtopilotBridge* bridge)
{
    delete bridge;
}

int otp_set_preset(OtopilotBridge* bridge, const char* preset_name, int is_2d_mode, unsigned int seed, double jitter_pct)
{
    return run_guarded(bridge, [&]()
    {
        require(preset_name, "preset_name");
        const PilotConfig cfg = pilot_presets::make(preset_name, is_2d_mode != 0, seed, jitter_pct);
        bridge->sim.set_pilot_config(cfg);
    });
}

const char* otp_list_presets()
{
    static const std::string kList = pilot_presets::names_csv();
    return kList.c_str();
}

int otp_start(OtopilotBridge* bridge, const char* hello_line, const char* aircraft_id, const char** hello_ack_line)
{
    return run_guarded(bridge, [&]()
    {
        require(hello_line, "hello_line");
        require(aircraft_id, "aircraft_id");
        require(hello_ack_line, "hello_ack_line");
        const Message hello_ack = bridge->sim.start(Message::decode(hello_line), aircraft_id);
        bridge->output = hello_ack.encode();
        *hello_ack_line = bridge->output.c_str();
    });
}

int otp_step(OtopilotBridge* bridge, const char* state_line, const char** command_line)
{
    return run_guarded(bridge, [&]()
    {
        require(state_line, "state_line");
        require(command_line, "command_line");
        const Message command = bridge->sim.step(Message::decode(state_line));
        bridge->output = command.encode();
        *command_line = bridge->output.c_str();
    });
}

const char* otp_last_error(const OtopilotBridge* bridge)
{
    if (bridge == nullptr)
    {
        return NO_BRIDGE;
    }
    return bridge->error.c_str();
}
