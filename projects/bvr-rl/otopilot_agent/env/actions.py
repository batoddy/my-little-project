"""Ajanın 3 kafalı eylem tanımı: [dönüş, itki, ateş].
  1. kafa (dönüş) : 9 dönüş adımı (sol 4/3/2/1.5g, düz, sağ 1.5/2/3/4g); irtifa savaş irtifasında sabit.
  2. kafa (itki)  : 3 art yakıcısız gaz kademesi: rölanti (0.10), orta (0.30), askeri (0.50).
  3. kafa (ateş)  : atma / at (tetik kilitliyken maskelenir, ardışık onayla ateşler)."""
from bvr_pilots.maneuvers import LEFT, RIGHT, TurnStep
from bvr_pilots.profiles import THROTTLE_IDLE, THROTTLE_MRT

ACTION_SET = "turns"
THROTTLE_MID = 0.30                  # orta gaz: rölanti (0.10) ile askeri güç (0.50) arası, art yakıcısız
TURN_G_LIMITS = (4.0, 3.0, 2.0, 1.5)


# 9 dönüş adımı: sol 4/3/2/1.5g, düz, sağ 1.5/2/3/4g. Gazı itki kafası belirler (THROTTLE_MRT yalnız varsayılan).
def build_actions():
    actions = [(f"sol {g_limit:g}g", TurnStep(LEFT, g_limit, THROTTLE_MRT)) for g_limit in TURN_G_LIMITS]
    actions.append(("düz", TurnStep(None, TurnStep.STRAIGHT_G_LIMIT, THROTTLE_MRT)))
    actions += [(f"sağ {g_limit:g}g", TurnStep(RIGHT, g_limit, THROTTLE_MRT)) for g_limit in reversed(TURN_G_LIMITS)]
    return actions


THROTTLE_CHOICES = (
    ("rölanti", THROTTLE_IDLE),
    ("orta", THROTTLE_MID),
    ("askeri", THROTTLE_MRT),
)
THROTTLE_NAMES = [name for name, _ in THROTTLE_CHOICES]
THROTTLE_VALUES = [value for _, value in THROTTLE_CHOICES]
THROTTLE_COUNT = len(THROTTLE_CHOICES)


# Rapordaki "Manevra payları" grafiğinin grupları: {grup: (eylem adları)}. Sağ ve sol birlikte.
def action_groups():
    groups = {"düz": ("düz",)}
    for g_limit in reversed(TURN_G_LIMITS):
        groups[f"dön {g_limit:g}g"] = (f"sol {g_limit:g}g", f"sağ {g_limit:g}g")
    return groups


ACTION_NAMES = [action_name for action_name, _ in build_actions()]
ACTION_COUNT = len(ACTION_NAMES)

FIRE_CHOICE_NAMES = ("atma", "at")
FIRE_CHOICE_COUNT = len(FIRE_CHOICE_NAMES)
FIRE_INDEX = 1                       # "at" seçeneğinin numarası

# Çıkış logit sırası: [dönüş (ACTION_COUNT), itki (THROTTLE_COUNT), ateş (atma, at)]
ACTION_NVEC = [ACTION_COUNT, THROTTLE_COUNT, FIRE_CHOICE_COUNT]
FIRE_LOGIT_INDEX = ACTION_COUNT + THROTTLE_COUNT + FIRE_INDEX
