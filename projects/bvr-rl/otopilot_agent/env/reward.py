"""ajan_v5.3 1-2-3 odul fonksiyonu + Ozgul Enerji PBRS + Pitbull/Zikzak duzenleyici.

  1. Bolum sonu (Terminal):
       enemy_down   : +1.00  (+0.04 / rafta kalan fuze, yalniz galibiyette)
       no_kill      : -0.40  (sure doldu veya winchester, kimse dusmedi)
       trade        : -0.70  (iki taraf da dustu)
       hit          : -1.10  (mavi vuruldu / cakildi)
  2. Adim-basi (Surekli):
       idle_step    : -0.0004 / adim (savunmayi cezalandirmadan pasif barisi kapatir)
       low_energy   : -0.004  / adim (yalniz Mach < 0.50 iken)
       turn_reversal: -0.001  / adim (yalniz sol <-> sag dogrudan ters yone sicramada)
  3. Potansiyel (PBRS):
       F(s, s') = gamma * Phi(s') - Phi(s)
       Phi(gercek bitis) = 0; sure dolumunda (truncation) Phi sifirlanmaz.
       Phi_enerji(s) = w_E * clip((h_m + v_mps^2 / (2 * g)) / H_ref, 0, 1)
         w_E = 0.08, H_ref = 17000.0 m, gamma = 0.995
  4. Kucuk Olay Odulu (somurulemez):
       pitbull_bonus: +0.02  / fuze (bir fuze ilk kez pitbull oldugunda tek seferlik; maks +0.08)
"""
from __future__ import annotations

from dataclasses import dataclass

from bvr_pilots import geometry

FEET_TO_METERS = 0.3048
KNOT_TO_MPS = 1852.0 / 3600.0
GRAVITY_MPS2 = 9.80665

REWARD_PARTS = (
    "vurma",
    "fuze_tasarrufu",
    "vuramama",
    "takas",
    "vurulma",
    "zaman",
    "dusuk_enerji",
    "zikzak",
    "pitbull",
    "pbrs_enerji",
)

REWARD_GROUPS = {
    "sonuc": ("vurma", "fuze_tasarrufu", "vuramama", "takas", "vurulma"),
    "surekli": ("zaman", "dusuk_enerji", "zikzak"),
    "olay": ("pitbull",),
    "potansiyel": ("pbrs_enerji",),
}


@dataclass(frozen=True)
class V5RewardConfig:
    enemy_down: float = 1.00
    missile_value: float = 0.04
    no_kill: float = -0.40
    trade: float = -0.70
    hit: float = -1.10
    idle_step: float = -0.0004
    low_energy: float = -0.004
    low_mach_threshold: float = 0.50
    turn_reversal: float = -0.001
    pitbull_bonus: float = 0.02
    energy_weight: float = 0.08
    h_ref_m: float = 17000.0
    gamma: float = 0.995


def specific_energy_potential(altitude_ft: float, tas_kt: float, cfg: V5RewardConfig = V5RewardConfig()) -> float:
    """Phi_enerji(s) = w_E * clip((h + v^2 / (2g)) / H_ref, 0, 1)."""
    h_m = float(altitude_ft) * FEET_TO_METERS
    v_mps = float(tas_kt) * KNOT_TO_MPS
    e_s = h_m + (v_mps * v_mps) / (2.0 * GRAVITY_MPS2)
    norm = max(0.0, min(e_s / max(cfg.h_ref_m, 1.0), 1.0))
    return cfg.energy_weight * norm


def picture_energy_potential(picture, cfg: V5RewardConfig = V5RewardConfig()) -> float:
    if picture is None or picture.own is None:
        return 0.0
    return specific_energy_potential(picture.own.altitude_ft, geometry.speed_kt(picture.own), cfg)


def compute_step_reward(
    *,
    phi_before: float,
    picture_after,
    is_agent_down: bool,
    is_enemy_down: bool,
    is_episode_over: bool,
    new_pitbull_count: int = 0,
    is_turn_reversal: bool = False,
    cfg: V5RewardConfig = V5RewardConfig(),
) -> tuple[dict[str, float], float]:
    """Bir karar adiminin odul kalemlerini ve yeni Phi(s') degerini doner.
    Bolum bittiyse Phi(bitis) = 0 (Ng et al. 1999 PBRS kosulu)."""
    parts = {k: 0.0 for k in REWARD_PARTS}

    if new_pitbull_count > 0:
        parts["pitbull"] = new_pitbull_count * cfg.pitbull_bonus
    if is_turn_reversal:
        parts["zikzak"] = cfg.turn_reversal

    if is_episode_over:
        is_true_terminal = is_agent_down or is_enemy_down
        phi_after = 0.0 if is_true_terminal else picture_energy_potential(picture_after, cfg)
        if is_enemy_down and not is_agent_down:
            parts["vurma"] = cfg.enemy_down
            ready_count = sum(1 for m in picture_after.own_missiles if m.state == "ready") if picture_after else 0
            parts["fuze_tasarrufu"] = ready_count * cfg.missile_value
        elif is_agent_down and is_enemy_down:
            parts["takas"] = cfg.trade
        elif is_agent_down:
            parts["vurulma"] = cfg.hit
        else:
            parts["vuramama"] = cfg.no_kill
    else:
        phi_after = picture_energy_potential(picture_after, cfg)
        parts["zaman"] = cfg.idle_step
        if picture_after is not None and picture_after.own is not None:
            if picture_after.own.mach < cfg.low_mach_threshold:
                parts["dusuk_enerji"] = cfg.low_energy

    parts["pbrs_enerji"] = cfg.gamma * phi_after - phi_before
    return parts, phi_after
