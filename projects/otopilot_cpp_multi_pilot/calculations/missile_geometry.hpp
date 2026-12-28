#pragma once

#include <optional>

#include "model/aircraft.hpp"
#include "model/missile.hpp"
#include "model/profiles/missile_profiles.hpp"

// Füze hesapları. Saf fonksiyonlar.
// Uçuş tablosu 10 km referans irtifasındadır (missile_flight_table.hpp).
// Farklı irtifalarda (altitude_ft != 32808.4 ft) RmaxFit'in irtifa eğrisiyle mesafe ve uçuş süresi ölçeklenir;
// 10 km'de ölçek tam 1.0'dır (eski 10 km tablosuyla birebir özdeş).
namespace missile_geometry
{
    inline constexpr double TABLE_REF_ALT_FT = 32808.39895013123;   // 10.000 m

    double range_nm(const Missile& missile, const Aircraft& target);       // NM, füze ile hedef arası 3B mesafe
    double closure_kt(const Missile& missile, const Aircraft& target);     // kt, füze-hedef mesafesinin azalma hızı; + yaklaşıyor

    // Referans 10 km tablosu için irtifa ölçek katsayıları (10 km'de ikisi de 1.0)
    double altitude_distance_scale(const MissileProfile& profile, double altitude_ft);
    double altitude_time_scale(const MissileProfile& profile, double altitude_ft);

    double flown_distance_nm(const MissileFlightTable& table, double flight_time_s);   // NM, 10 km tablosu
    double flown_distance_nm(const MissileProfile& profile, double flight_time_s, double altitude_ft);

    std::optional<double> time_to_close_s(const MissileFlightTable& table, double flight_time_s, double added_speed_kt, double distance_nm);
    std::optional<double> time_to_close_s(const MissileProfile& profile, double flight_time_s, double added_speed_kt, double distance_nm, double altitude_ft);

    double most_closed_nm(const MissileFlightTable& table, double flight_time_s, double added_speed_kt);
    double most_closed_nm(const MissileProfile& profile, double flight_time_s, double added_speed_kt, double altitude_ft);

    std::optional<double> catch_time_left_s(const Missile& missile, double altitude_ft = TABLE_REF_ALT_FT);

    // Pitbull'a kalan süre (s); erişemezse yok.
    std::optional<double> pitbull_time_left_s(const MissileProfile& profile, double flight_time_s, double range_nm, double target_closing_kt, double altitude_ft = TABLE_REF_ALT_FT);
    std::optional<double> pitbull_time_left_s(const Missile& missile, double target_closing_kt, double altitude_ft = TABLE_REF_ALT_FT);
    std::optional<double> pitbull_time_left_s(const Missile& missile);

    // Hedefe yetişme payı (NM); + yetişir, − eksik kalır.
    double catch_margin_nm(const MissileProfile& profile, double flight_time_s, double range_nm, double target_closing_kt, double altitude_ft = TABLE_REF_ALT_FT);
    double catch_margin_nm(const Missile& missile, double target_closing_kt, double altitude_ft = TABLE_REF_ALT_FT);
    double catch_margin_nm(const Missile& missile);

    bool is_threat_tracking_or_aimed(const Missile& threat, const Aircraft& target);
}
