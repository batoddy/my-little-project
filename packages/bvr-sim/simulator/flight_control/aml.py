"""NASA AML uçuş kontrolü: yön/irtifa/g komutundan yatış hızı ve yük komutu (TASARIM.md katman 1–5).

Akış (her fizik adımında):
  1. istenen yön vektörü D: komut yönü (iz açısının en fazla 90° önü) + irtifa hatasından uçuş yolu açısı
  2. hata açısı ε = ∠(V̂, D); istenen dik ivme a = V·K_POINT·ε, D'ye doğru (işaret etme)
  3. L = a − g⊥ g_limit'i aşıyorsa manevra düzlemi: dikey bileşen korunur, kalan yük yanala, |L| = g_limit
  4. φ_d = L'nin V̂ çevresindeki açısı → bang-bang + doğrusal yatış hızı komutu
  5. n_d = |L|/g → FBW adaptörü

İki yol, aynı sonuç:
  _update_target    : hedef kipinin sıcak yolu (eğitimde her fizik adımında, iki uçak için). Aşağıdaki küçük vektör
                      fonksiyonları (vec3, geometry) satır içine alınmış, tekrarlanan hesaplar (level_frame, model
                      okumaları) bir kez yapılır. İşlemler başvuru yolundakiyle aynı sırada: sonuç bit düzeyinde aynıdır.
  _update_reference : okunabilir başvuru: fonksiyonlarla yazılmış asıl tanım. Doğrudan / çubuk kipleri ve control_state'i
                      olmayan modeller bunu kullanır. Eşdeğerliği tests/test_flight_control.py (HotPathEquivalenceTest) sabitler:
                      birini değiştiren ötekini de değiştirir.
"""
import math
from math import acos, atan2, copysign, cos, degrees, hypot, pi, radians, sin, sqrt

from simulator.flight_control import parameters as P
from simulator.flight_control.fbw import FBWAdapter
from simulator.flight_control.geometry import (DOWN, bank_angle, body_axes, direction, level_frame,
                                               perpendicular, unit, wrap_pi)
from simulator.physics.jsbsim_model import PHYSICS_DT_S
from simulator.vec3 import add3, clip, divide3, dot3, negate3, norm3, scale3, subtract3

TWO_PI = 2.0 * math.pi                                     # geometry.wrap_pi ile aynı değer


class AMLController:
    def __init__(self, parameters=P):                      # uçağın ayarı (parameters.for_aircraft); verilmezse F-16
        self.parameters = parameters
        self.fbw = FBWAdapter(parameters)
        self.constants = hot_path_constants(parameters)    # sıcak yolun sabitleri: parametreler kurulumda bir kez okunur

    def update(self, command, model):
        if (command.mode == "target" and hasattr(model, "control_state")):
            self._update_target(command, model)
        else:
            self._update_reference(command, model)

    def _update_target(self, command, model):
        """Hedef kipi (yön/irtifa/g), satır içi. Her satırın sağında başvuru yolundaki karşılığı yazar."""
        (k_h, vz_down_neg, vz_up, lead, k_point, a_down_neg, a_up, g0, gravity_compensation, n_min,
         pitch_slow_error, pitch_slow_rate, pdot_per_qbar, p_max, k_phi, default_g_limit, saturated_limit_s) = self.constants
        g_limit = command.g_limit if command.g_limit is not None else default_g_limit
        vn, ve, vd, roll_deg, pitch_deg, yaw_deg, alt_m, load_now, qbar_pa, p_dps = model.control_state()
        speed = sqrt(vn * vn + ve * ve + vd * vd)                                   # norm3(velocity)
        vx, vy, vz = vn / speed, ve / speed, vd / speed                             # v_hat = divide3(velocity, speed)
        roll, pitch, yaw = radians(roll_deg), radians(pitch_deg), radians(yaw_deg)
        cr, sr, cp, sp, cy, sy = cos(roll), sin(roll), cos(pitch), sin(pitch), cos(yaw), sin(yaw)
        dx, dy, dz = cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp        # body_axes: down (z gövde)

        # 1. İstenen yön vektörü D: desired_gamma + desired_direction
        track = radians(degrees(atan2(ve, vn)) % 360.0)                             # flight_path_deg[1]: iz açısı χ
        climb = min(max(k_h * (command.altitude_m - alt_m), vz_down_neg), vz_up)    # clip(K_H·Δh, −VZ_DOWN, VZ_UP)
        gamma_d = atan2(climb, speed)
        heading = track + min(max((radians(command.heading_deg) - track + pi) % TWO_PI - pi, -lead), lead)
        cos_gamma = cos(gamma_d)
        tx, ty, tz = cos_gamma * cos(heading), cos_gamma * sin(heading), -sin(gamma_d)   # direction(heading, γ)

        g_plane = g_limit
        if (self.fbw.saturated_s > saturated_limit_s):                              # fbw.load_unreachable()
            g_plane = min(max(load_now, 1.0), g_limit)

        # 2–3. İşaret etme ve manevra düzlemi: lift_command
        dot_tv = tx * vx + ty * vy + tz * vz                                        # dot3(target, v_hat) = dot3(v_hat, target)
        error_angle = acos(min(max(dot_tv, -1.0), 1.0))
        px, py, pz = tx - vx * dot_tv, ty - vy * dot_tv, tz - vz * dot_tv           # perpendicular(target, v_hat)
        norm = sqrt(px * px + py * py + pz * pz)
        k = speed * k_point * error_angle
        if (norm > 1e-9):                                                           # scale3(unit(...), k)
            ax, ay, az = px / norm * k, py / norm * k, pz / norm * k
        else:
            ax, ay, az = 0.0 * k, 0.0 * k, 0.0 * k
        d_down = 0.0 * vx + 0.0 * vy + 1.0 * vz                                     # level_frame: dot3(DOWN, v_hat)
        qx, qy, qz = 0.0 - vx * d_down, 0.0 - vy * d_down, 1.0 - vz * d_down       # perpendicular(DOWN, v_hat)
        norm = sqrt(qx * qx + qy * qy + qz * qz)
        if (norm > 1e-9):                                                           # z = unit(...)
            zx, zy, zz = qx / norm, qy / norm, qz / norm
        else:
            zx, zy, zz = 0.0, 0.0, 0.0
        if (zx or zy or zz):                                                        # any(z): y = cross3(z, v_hat)
            yx, yy, yz = zy * vz - zz * vy, zz * vx - zx * vz, zx * vy - zy * vx
        else:                                                                       # V̂ dikey: başvurudaki yedek yol
            right = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp)       # body_axes: right (y gövde)
            (zx, zy, zz), (yx, yy, yz) = level_frame((vx, vy, vz), right)
        ux, uy, uz = -zx, -zy, -zz                                                  # up = negate3(down_level)
        dot_au = ax * ux + ay * uy + az * uz                                        # dot3(accel, up)
        lx, ly, lz = ax - ux * dot_au, ay - uy * dot_au, az - uz * dot_au           # lateral
        accel_up = min(max(dot_au, a_down_neg), a_up)
        gravity_up = g0 * (0.0 * zx + 0.0 * zy + 1.0 * zz)                          # G0·dot3(DOWN, down_level)
        side_norm = sqrt(lx * lx + ly * ly + lz * lz)                               # norm3(lateral)
        limit = g_plane * g0
        lift_up = accel_up + gravity_up
        side_lift = side_norm
        is_maneuver_plane = False
        if not (hypot(lift_up, side_norm) <= limit):                                # manevra düzlemi (NaN'da da başvuru gibi)
            lift_up = min(accel_up + gravity_compensation * gravity_up, limit)
            side_lift = sqrt(max(limit * limit - lift_up * lift_up, 0.0))
            is_maneuver_plane = True
        if (side_norm > 1e-9):                                                      # unit(lateral)
            ex, ey, ez = lx / side_norm, ly / side_norm, lz / side_norm
        else:
            ex, ey, ez = 0.0, 0.0, 0.0
        lift_x = ux * lift_up + ex * side_lift                                      # add3(scale3(up, ·), scale3(unit, ·))
        lift_y = uy * lift_up + ey * side_lift
        lift_z = uz * lift_up + ez * side_lift

        # 4–5. Yatış ve yük: bank_angle (aynı level_frame), pitch_slowly, roll_in_limit, roll_rate_command
        bank_target = atan2(lift_x * yx + lift_y * yy + lift_z * yz, -(lift_x * zx + lift_y * zy + lift_z * zz))
        nx, ny, nz = -dx, -dy, -dz                                                  # negate3(down)
        bank_now = atan2(nx * yx + ny * yy + nz * yz, -(nx * zx + ny * zy + nz * zz))
        bank_error = (bank_target - bank_now + pi) % TWO_PI - pi                    # wrap_pi
        roll_rate = radians(p_dps)                                                  # body_rates_dps[0]
        lift_g = sqrt(lift_x * lift_x + lift_y * lift_y + lift_z * lift_z) / g0     # norm3(lift) / G0
        load_cmd = g_limit if is_maneuver_plane else min(max(lift_g, n_min), g_limit)
        if (abs(bank_error) > pitch_slow_error and abs(roll_rate) > pitch_slow_rate):     # pitch_slowly
            load_cmd = max(0.5 * (load_now + load_cmd), n_min)
        vertical_target = lift_g * cos(bank_target)                                 # roll_in_limit
        cos_now = cos(bank_now)
        if not (vertical_target <= 0.0 or cos_now <= 0.0):
            load_cmd = max(min(load_cmd, vertical_target / cos_now), n_min)
        pdot_max = radians(pdot_per_qbar * qbar_pa / 1000.0)                        # roll_rate_command
        size = abs(bank_error)
        roll_rate_cmd = copysign(min(p_max, sqrt(2.0 * pdot_max * size), k_phi * size), bank_error)
        self.fbw.update(model, roll_rate_cmd, load_cmd, command.throttle, PHYSICS_DT_S, load_now)

    def _update_reference(self, command, model):
        if (command.mode == "stick"):                      # ham çubuk: otopilot devre dışı
            self.fbw = FBWAdapter(self.parameters)         # otopilota dönüşte eski integral kalmasın
            model.set_controls(command.aileron, command.elevator, command.rudder, command.throttle)
            return
        P = self.parameters
        g_limit = command.g_limit if command.g_limit is not None else P.DEFAULT_G_LIMIT
        velocity = model.velocity_ned_mps
        speed = norm3(velocity)
        v_hat = divide3(velocity, speed)
        _, right, down = body_axes(*(math.radians(a) for a in (model.roll_deg, model.pitch_deg, model.yaw_deg)))

        if (command.mode == "direct"):                     # yatış + g doğrudan: üst katmanlar atlanır, aynı yatış/g döngüleri
            bank_error = wrap_pi(math.radians(command.bank_deg) - bank_angle(negate3(down), v_hat, right))
            self.fbw.update(model, roll_rate_command(bank_error, model.qbar_pa, P), command.g, command.throttle, PHYSICS_DT_S)
        else:
            track = math.radians(model.flight_path_deg[1])                    # iz açısı χ: hız vektörünün yönü
            target = desired_direction(math.radians(command.heading_deg), track,
                                       desired_gamma(command.altitude_m - model.alt_m, speed, P), P)
            g_plane = g_limit                                  # manevra düzleminin kurulduğu yük
            if self.fbw.load_unreachable():                    # F-16 FBW yüksek irtifada g_limit'e çıkamıyor (AML §4.3'teki sorun)
                g_plane = clip(model.load_factor, 1.0, g_limit)
            lift, maneuver_plane = lift_command(v_hat, speed, target, g_plane, right, P)

            bank_target, bank_now = bank_angle(lift, v_hat, right), bank_angle(negate3(down), v_hat, right)
            bank_error = wrap_pi(bank_target - bank_now)
            roll_rate = math.radians(model.body_rates_dps[0])
            load_desired = g_limit if maneuver_plane else clip(norm3(lift) / P.G0_MPS2, P.N_MIN, g_limit)
            load_cmd = pitch_slowly(load_desired, model.load_factor, bank_error, roll_rate, P)
            load_cmd = roll_in_limit(load_cmd, norm3(lift) / P.G0_MPS2 * math.cos(bank_target), bank_now, P)
            self.fbw.update(model, roll_rate_command(bank_error, model.qbar_pa, P), load_cmd, command.throttle, PHYSICS_DT_S)


def hot_path_constants(P):
    """_update_target'in sabitleri, açtığı sırayla. Türetilmiş olanlar (işaret, radyan) başvuru yolundaki ifadeyle aynı."""
    return (P.K_H, -P.VZ_DOWN_MAX, P.VZ_UP_MAX, math.radians(P.HEADING_LEAD_MAX_DEG), P.K_POINT,
            -P.A_DOWN_MAX, P.A_UP_MAX, P.G0_MPS2, P.GRAVITY_COMPENSATION, P.N_MIN,
            math.radians(P.PITCH_SLOW_ROLL_ERROR_DEG), math.radians(P.PITCH_SLOW_ROLL_RATE_DPS), P.PDOT_PER_QBAR,
            math.radians(P.P_MAX_DPS), P.K_PHI, P.DEFAULT_G_LIMIT, P.SATURATED_S)


# =============================================================================
# 1. İSTENEN YÖN VEKTÖRÜ
# =============================================================================

def desired_gamma(altitude_error_m, speed_mps, P=P):
    """İrtifa hatasından istenen uçuş yolu açısı, rad (yukarı +)."""
    climb = clip(P.K_H * altitude_error_m, -P.VZ_DOWN_MAX, P.VZ_UP_MAX)
    return math.atan2(climb, speed_mps)


def desired_direction(heading_cmd, track, gamma_d, P=P):
    """İstenen yön vektörü D. Yön farkı ±HEADING_LEAD_MAX ile kırpılır: dönüş yönü en kısa yoldan,
    180°'lik dönüşte de düzlem yatay kalır (yoksa D ≈ −V̂ olur, düzlemi irtifa gürültüsü seçer: takla)."""
    lead = math.radians(P.HEADING_LEAD_MAX_DEG)
    return direction(track + clip(wrap_pi(heading_cmd - track), -lead, lead), gamma_d)


# =============================================================================
# 2–3. İŞARET ETME VE MANEVRA DÜZLEMİ
# =============================================================================

def lift_command(v_hat, speed_mps, target, g_limit, right, P=P):
    """İstenen kaldırma ivmesi (NED, m/s²) ve manevra düzlemi kipinde olup olmadığı.

    İşaret etme: a = V·K_POINT·ε ê (ê: D'ye doğru, V̂'ye dik). Yukarı bileşeni A_UP/A_DOWN ile kırpılır
    (irtifa değişimi için ters dönüp çekmesin). L = a − g⊥. |L| g_limit'i aşarsa manevra düzlemi
    (AML: büyük hatada azami yük): yerçekiminin GRAVITY_COMPENSATION kadarı dengelenir (1: irtifa korunur,
    0: AML orijinali, kaldırma tamamen D'ye doğru), kalan yük yanal bileşene verilir.
    """
    error_angle = math.acos(clip(dot3(v_hat, target), -1.0, 1.0))
    accel = scale3(unit(perpendicular(target, v_hat)), speed_mps * P.K_POINT * error_angle)
    down_level, _ = level_frame(v_hat, right)
    up = negate3(down_level)                               # yatışsız kaldırma yönü
    lateral = subtract3(accel, scale3(up, dot3(accel, up)))
    accel_up = clip(dot3(accel, up), -P.A_DOWN_MAX, P.A_UP_MAX)                # irtifa değişimi için dikey ivme
    gravity_up = P.G0_MPS2 * dot3(DOWN, down_level)                            # g·cosγ
    side_lift = norm3(lateral)
    limit = g_limit * P.G0_MPS2
    if (math.hypot(accel_up + gravity_up, side_lift) <= limit):                # işaret etme
        lift = add3(scale3(up, accel_up + gravity_up), scale3(unit(lateral), side_lift))
        is_maneuver_plane = False
    else:
        up_lift = min(accel_up + P.GRAVITY_COMPENSATION * gravity_up, limit)  # manevra düzlemi
        side_lift = math.sqrt(max(limit * limit - up_lift * up_lift, 0.0))
        lift = add3(scale3(up, up_lift), scale3(unit(lateral), side_lift))
        is_maneuver_plane = True
    return lift, is_maneuver_plane


# =============================================================================
# 4. YATIŞ HIZI KOMUTU (CR-145004)
# =============================================================================

def roll_rate_command(bank_error, qbar_pa, P=P):
    """p_kom = sign(φe)·min(p_max, √(2·ṗ_max·|φe|), Kφ·|φe|), rad/s. ṗ_max dinamik basınçla ölçeklenir."""
    pdot_max = math.radians(P.PDOT_PER_QBAR * qbar_pa / 1000.0)
    size = abs(bank_error)
    return math.copysign(min(math.radians(P.P_MAX_DPS), math.sqrt(2.0 * pdot_max * size), P.K_PHI * size), bank_error)


# =============================================================================
# 5. YÜK KOMUTU
# =============================================================================

def roll_in_limit(load_cmd, vertical_target, bank_now, P=P):
    """Yatış oturmadan çekilen yük fazla dikey kaldırma üretir (out başında tırmanma).
    Yükün dikey bileşeni istenenden fazla olmasın: n·cos(φ_şimdi) ≤ n_d·cos(φ_d) (uçuş mekaniği, ayar sayısı yok).
    Ters yatışta (cos ≤ 0) sınır uygulanmaz."""
    cos_now = math.cos(bank_now)
    if vertical_target <= 0.0 or cos_now <= 0.0:
        return load_cmd
    return max(min(load_cmd, vertical_target / cos_now), P.N_MIN)


def pitch_slowly(load_desired, load_now, bank_error, roll_rate, P=P):
    """CR-145004 s.60: büyük yatış sürerken yunuslama hedefi şimdiki ile istenenin ortası."""
    if (abs(bank_error) > math.radians(P.PITCH_SLOW_ROLL_ERROR_DEG)
            and abs(roll_rate) > math.radians(P.PITCH_SLOW_ROLL_RATE_DPS)):
        return max(0.5 * (load_now + load_desired), P.N_MIN)
    return load_desired
