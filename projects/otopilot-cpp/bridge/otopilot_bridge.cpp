#include "bridge/otopilot_bridge.hpp"

#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include "control/sim.hpp"
#include "io/messages.hpp"

struct OtopilotBridge
{
    Sim sim;
    std::string output;   // son dönen mesaj satırı | otp_start, otp_step yazar
    std::string error;    // son hatanın açıklaması | run_guarded yazar
};

namespace
{
    const char* NO_BRIDGE = "Kopru yok (otp_create basarisiz ya da kopru kapatildi).";

    // Gövdeyi çalıştırır; C++ istisnasını hata koduna ve açıklamaya çevirir (istisna C sınırını geçmez).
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
    void require(Pointer pointer, const char* name)   // nullptr girdi metni ya da çıktı yeri tanımsız davranıştır: önce hata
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
