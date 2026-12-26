"""Sim'in main.py'sinin kullanabileceği RL projesine özgü kontrolcüler. Sim bu modülü yalnız adla ("modül:fonksiyon")
içe aktarır. Operatör ve kurallı pilot (pilot dosyası) kontrolcüleri pilot paketindedir: bvr_pilots.controller.

  model_controller : eğitilmiş donmuş 3-kafalı PPO modeli (ModelPilot); ayarlar: path, stage (gözlemdeki zaman payı
                     için; varsayılan target_exam.yaml'daki süre).
"""
from pathlib import Path

from bvr_pilots.controller import PilotController, new_picture
from otopilot_agent.agent_pilots import MODEL_INSIGHT_COLUMNS, ModelPilot, load_frozen_ppo
from otopilot_agent.env.actions import ACTION_COUNT, FIRE_LOGIT_INDEX, THROTTLE_COUNT
from otopilot_agent.env.observation import CAN_FIRE_INDEX, observation_size
from otopilot_agent.recording.episode_recorder import agent_annotate, decision_channels
from otopilot_agent.settings import load_common, load_stage, load_target_exam


def model_controller(aircraft_id, scenario, path, stage=None):
    common = load_common()
    model_path = Path(path).resolve()
    if (not model_path.is_file()):
        raise ValueError(f"Model dosyası yok: {model_path}")
    model = load_frozen_ppo(str(model_path))
    fire_time_limit_s = (load_stage(stage).episode.fire_time_limit_s if (stage is not None)
                         else load_target_exam().fire_time_limit_s)

    expected = (observation_size(ACTION_COUNT, THROTTLE_COUNT), ACTION_COUNT, THROTTLE_COUNT)
    actual = (model.observation_space.shape[0], int(model.action_space.nvec[0]),
              int(model.action_space.nvec[1]) if len(model.action_space.nvec) >= 2 else 0)
    if (len(model.action_space.nvec) != 3 or actual != expected):
        raise ValueError(f"Uyumsuz model boyutu {actual} (nvec={list(model.action_space.nvec)}), beklenen {expected}.")

    model.policy.masked_logit_index = FIRE_LOGIT_INDEX
    model.policy.mask_observation_index = CAN_FIRE_INDEX
    pilot = ModelPilot(model_path, common, fire_time_limit_s, state="MODEL", record_insight=True)
    controller = PilotController(aircraft_id, pilot, new_picture(scenario, common.missile_slots),
                                 channels=decision_channels(MODEL_INSIGHT_COLUMNS),
                                 annotate=agent_annotate(MODEL_INSIGHT_COLUMNS),
                                 kind="rl", is_recording=True)
    return controller
