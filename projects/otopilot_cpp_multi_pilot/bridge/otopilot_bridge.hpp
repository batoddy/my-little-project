#pragma once

// C arayüzü (otopilot_bridge.dll): Python, TCP yerine süreç içinde bu fonksiyonları çağırır.
// Eski otopilot-bridge (OTP_API_VERSION = 1) ile %100 uyumludur; ek olarak otp_set_preset ve otp_list_presets sunar.

#define OTP_EXPORT extern "C" __declspec(dllexport)

inline constexpr int OTP_API_VERSION = 1;
inline constexpr int OTP_OK = 0;
inline constexpr int OTP_ERROR = 1;

struct OtopilotBridge;

OTP_EXPORT int otp_api_version();
OTP_EXPORT OtopilotBridge* otp_create();
OTP_EXPORT void otp_destroy(OtopilotBridge* bridge);

// Pilot tipini ve 2D/3D zarfını seçer (otp_start'tan önce çağrılması önerilir).
//   preset_name : "standart_skate" | "kisa_skate" | "banzai" | "uzun_skate" | "flank_notcher" | "tuzak_kacan"
//   is_2d_mode  : 1 = 2D ajan_v5 zarfı (max_thr=0.50, max_g=4.0, sabit irtifa), 0 = 3D tam zarf (AB + 6g + dalış)
//   seed        : 0 = deterministik varsayılan; >0 = sol/sağ ve jitter için tohum
//   jitter_pct  : 0.0..0.25 arası eşik çeşitliliği (örn. 0.10 = ±%10)
OTP_EXPORT int otp_set_preset(OtopilotBridge* bridge, const char* preset_name, int is_2d_mode, unsigned int seed, double jitter_pct);

// Virgülle ayrılmış geçerli pilot adlarını döner.
OTP_EXPORT const char* otp_list_presets();

OTP_EXPORT int otp_start(OtopilotBridge* bridge, const char* hello_line, const char* aircraft_id, const char** hello_ack_line);
OTP_EXPORT int otp_step(OtopilotBridge* bridge, const char* state_line, const char** command_line);
OTP_EXPORT const char* otp_last_error(const OtopilotBridge* bridge);
