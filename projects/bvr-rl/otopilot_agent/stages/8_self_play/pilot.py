"""8. aşama, self-play: %70 olasılıkla havuzdaki (OTOPILOT_SELFPLAY_POOL) donmuş bir önceki modelle (ModelPilot),
%30 olasılıkla (ya da havuz boşsa) çapa kırmızısıyla dövüşür. Çapa: episode.yaml → anchor_pilots'tan ağırlıkla seçilen
pilot dosyası (packages/bvr-pilots/pilotlar/<ad>.yaml); liste boşsa 7. aşamanın pilotu (episode.yaml → enemy_pilot)."""
import json
import os
from pathlib import Path

from bvr_pilots.pilot_file import pilot_from_file
from otopilot_agent.agent_pilots import ModelPilot
from otopilot_agent.settings import load_common, load_stage, read_yaml

ANCHOR_STAGE = "7_normal_dusman_genel"   # anchor_pilots boşsa çapa: bu aşamanın kırmızısı

_EPISODE_CFG = read_yaml(Path(__file__).parent / "episode.yaml")
SELF_PLAY_SHARE = float(_EPISODE_CFG.get("self_play_share", 0.70))
ANCHOR_PILOTS = {str(n): float(w) for n, w in (_EPISODE_CFG.get("anchor_pilots") or {}).items() if float(w) > 0.0}
FIRE_TIME_LIMIT_S = 600.0


def _load_pool_paths():
    pool_env = os.environ.get("OTOPILOT_SELFPLAY_POOL", "")
    if (not pool_env):
        return []
    pool_file = Path(pool_env)
    if (not pool_file.exists()):
        return []
    try:
        paths = json.loads(pool_file.read_text(encoding="utf-8"))
        return [p for p in paths if Path(p).exists()]
    except (OSError, ValueError):
        return []


# anchor_pilots'tan ağırlığa göre bir pilot dosyası adı; liste boşsa None.
def _pick_anchor_pilot(rng):
    if (not ANCHOR_PILOTS):
        return None
    draw = rng.random() * sum(ANCHOR_PILOTS.values())
    cumulative = 0.0
    for name, weight in ANCHOR_PILOTS.items():
        cumulative += weight
        if (draw < cumulative):
            break
    return name


def enemy_pilot(rng, exam_flight_index=None):
    pool_paths = _load_pool_paths()
    if (pool_paths and rng.random() < SELF_PLAY_SHARE):
        chosen = pool_paths[int(rng.integers(len(pool_paths)))]
        pilot = ModelPilot(chosen, load_common(), FIRE_TIME_LIMIT_S)
        chosen_path = Path(chosen)
        description = f"self-play ({chosen_path.parent.parent.name}/{chosen_path.stem})"
        return pilot, description
    name = _pick_anchor_pilot(rng)
    if (name is None):
        pilot, description = load_stage(ANCHOR_STAGE).enemy_pilot(rng, exam_flight_index)
    else:
        pilot, description = pilot_from_file(name, rng, exam_flight_index)
    return pilot, f"çapa-{description}"
