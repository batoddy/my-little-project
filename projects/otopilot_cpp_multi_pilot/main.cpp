#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "control/sim.hpp"
#include "io/connection.hpp"
#include "model/pilot_config.hpp"

// Kullanim:
//   main.exe [--aircraft <id>] [--preset <tip>] [--2d | --3d] [--seed <N>] [--jitter <0..0.25>] [IPv4] [port]
//   main.exe --list-presets
int main(int argc, char* argv[])
{
    try
    {
        std::string aircraft_id;
        std::string preset_name = "standart_skate";
        bool is_2d_mode = true;
        unsigned int seed = 0;
        double jitter_pct = 0.0;
        std::vector<std::string> positional;

        for (int index = 1; index < argc; ++index)
        {
            const std::string argument = argv[index];
            if (argument == "--list-presets")
            {
                std::cout << pilot_presets::names_csv() << '\n';
                return 0;
            }
            else if (argument == "--aircraft" && index + 1 < argc)
            {
                aircraft_id = argv[++index];
            }
            else if (argument == "--preset" && index + 1 < argc)
            {
                preset_name = argv[++index];
            }
            else if (argument == "--2d")
            {
                is_2d_mode = true;
            }
            else if (argument == "--3d")
            {
                is_2d_mode = false;
            }
            else if (argument == "--seed" && index + 1 < argc)
            {
                seed = static_cast<unsigned int>(std::stoul(argv[++index]));
            }
            else if (argument == "--jitter" && index + 1 < argc)
            {
                jitter_pct = std::stod(argv[++index]);
            }
            else
            {
                positional.push_back(argument);
            }
        }

        const std::string host = positional.size() > 0 ? positional[0] : "127.0.0.1";
        const int port = positional.size() > 1 ? std::stoi(positional[1]) : 6000;

        Sim sim;
        sim.set_pilot_config(pilot_presets::make(preset_name, is_2d_mode, seed, jitter_pct));

        Connection connection(host, static_cast<unsigned short>(port));
        connection.send_hello_ack(sim.start(connection.receive_hello(), aircraft_id));

        Message state;
        while (connection.receive(state))
        {
            connection.send(sim.step(state));
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "Hata: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
