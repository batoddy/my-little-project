#pragma once

// C arayüzü (otopilot_bridge.dll): Python, TCP yerine süreç içinde bu fonksiyonları çağırır (packages/otopilot-bridge).
// Bir köprü = bir Sim = yönetilen bir uçak; main.cpp'nin TCP döngüsünün aynısı, taşıma yolu fonksiyon çağrısı.
//   Metinler: protokol v3 mesaj satırları, UTF-8 ({"kind", "tick", "data"}; io/messages.hpp).
//   Dönen metin köprünün içinde yaşar: aynı köprüde bir sonraki çağrıya kadar geçerlidir, çağıran hemen kopyalar.
//   Hata: fonksiyon OTP_ERROR döner, açıklama otp_last_error'dadır. Hiçbir C++ istisnası bu sınırı geçmez.
//   Bir köprü tek iş parçacığından kullanılır; aynı süreçte birden çok köprü olabilir (C++'ın global durumu yok).

#define OTP_EXPORT extern "C" __declspec(dllexport)

inline constexpr int OTP_API_VERSION = 1;   // C arayüzünün sürümü: imza ya da kural değişince artar (Python tarafı denetler)
inline constexpr int OTP_OK = 0;
inline constexpr int OTP_ERROR = 1;

struct OtopilotBridge;   // içi .cpp'de

OTP_EXPORT int otp_api_version();                                       // OTP_API_VERSION
OTP_EXPORT OtopilotBridge* otp_create();                                // yeni köprü; oluşturulamazsa nullptr
OTP_EXPORT void otp_destroy(OtopilotBridge* bridge);                    // nullptr verilirse bir şey yapmaz

// hello satırı ve yönetilecek uçağın id'si (boşsa hello.available'ın ilki) → hello_ack satırı (Sim::start).
OTP_EXPORT int otp_start(OtopilotBridge* bridge, const char* hello_line, const char* aircraft_id, const char** hello_ack_line);

// state satırı → command satırı (Sim::step); her tick çağrılır (hello_ack: decision_every_ticks = 1).
OTP_EXPORT int otp_step(OtopilotBridge* bridge, const char* state_line, const char** command_line);

OTP_EXPORT const char* otp_last_error(const OtopilotBridge* bridge);    // son hatanın açıklaması; hata yoksa boş metin
