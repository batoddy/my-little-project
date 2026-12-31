"""ajan_v6.0 (2D F-16 AESA Sensor + GRU(128) + Asimetrik Kritik) zorunlu dogrulama kapilari (8 test)."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from bvr_pilots.geometry import Kinematics
from bvr_pilots.picture import EnemyMissile, OwnMissile, Picture
from bvr_pilots.pilots import can_fire
from bvr_pilots.profiles import aircraft_profile
from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NAMES, THROTTLE_COUNT, THROTTLE_NAMES
from otopilot_agent.env.combat_env import V5CombatEnv
from otopilot_agent.env.config import load_agent_config
from otopilot_agent.env.observation import CAN_FIRE_INDEX, OWN_MISSILE_SIZE, OWN_MISSILE_SLOTS
from otopilot_agent.env.observation_sensor import (
    SENSOR_OWN_MISSILE_END,
    SENSOR_OWN_MISSILE_START,
    SENSOR_WARNING_END,
    SENSOR_WARNING_SIZE,
    SENSOR_WARNING_SLOTS,
    SENSOR_WARNING_START,
    SensorObservationState,
    build_sensor_observation,
    sensor_observation_feature_names,
    sensor_observation_size,
    truth_state_size,
)
from otopilot_agent.env.scenarios import EXAM_GEOMETRIES_10_SENSOR, build_scenario
from otopilot_agent.eval.model_controller import V5ModelController, is_recurrent_model
from otopilot_agent.training.policy_gru import RecurrentAsymmetricPolicy, SensorAttentionExtractor, TruthAttentionExtractor
from otopilot_agent.training.recurrent_ppo import RecurrentKLAsymmetricPPO
from otopilot_agent.training.train_bc import build_v6_gru_model, train_bc_model
from simulator.session import Session
from simulator.simulation import Simulation

V6_CONFIG_PATH = Path(__file__).resolve().parents[3] / "ajanlar" / "ajan_v6" / "v6.0" / "config.yaml"


def test_1_config_yaml_loads_v6_spec():
    cfg = load_agent_config(V6_CONFIG_PATH)
    assert cfg.ajan_adi == "ajan_v6.0"
    assert cfg.ortam.gercekci_sensorler is True
    assert cfg.ortam.baslangic_menzili_nm == (50.0, 60.0)
    assert cfg.ag_mimarisi.mimari_tipi == "gru"
    assert cfg.ag_mimarisi.gru_gizli_boyut == 128
    assert cfg.ag_mimarisi.asimetrik_kritik is True
    assert cfg.ag_mimarisi.gru_sekans_uzunlugu_adim == 32
    assert math.isclose(cfg.rakipler.gercek_cpp_orani, 0.20)
    assert math.isclose(cfg.rakipler.sensorlu_iosm_orani, 0.50)
    assert math.isclose(cfg.rakipler.sensorlu_self_play_orani, 0.30)
    sc = cfg.sensorler.to_sim_world_dict()
    assert sc["maw_mode"] == "uv_boost"
    assert sc["rwr_range_nm"] == 110.0
    assert sc["look_down_margin_m"] == 300.0
    assert sc["notch_speed_kt"] == 15.0


def test_2_tam2_sensor_shape_and_attention_permutation_invariance():
    assert sensor_observation_size(ACTION_COUNT, THROTTLE_COUNT) == 100
    assert truth_state_size(ACTION_COUNT, THROTTLE_COUNT) == 134
    names = sensor_observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
    assert len(names) == 100
    assert names[CAN_FIRE_INDEX][1] == "ben: tetik_acik_mi"

    pic = Picture(max_missile_slots=4, aircraft_types={"blue": "F16", "red": "F16"})
    pic.own_id, pic.enemy_id = "blue", "red"
    pic.profile = pic.enemy_profile = aircraft_profile("F16")
    pic.time_s = 50.0
    pic.own = Kinematics(59.0, 18.0, 32808.4, 0.0, 0.0, 0.0, 580.0, 1.0, (580.0, 0.0, 0.0))
    pic.combat_altitude_ft = 32808.4
    pic.enemy = pic.enemy_estimated = Kinematics(59.5, 18.0, 32808.4, 180.0, 0.0, 0.0, 580.0, 1.0, (-580.0, 0.0, 0.0))
    pic.enemy_tracked = True
    pic.enemy_track_age_s = 0.0
    pic.range_3d_nm = pic.range_2d_nm = 30.0
    pic.rwr_enemy_active = True
    pic.rwr_enemy_bearing_deg = 5.0
    pic.enemy_missiles[0] = EnemyMissile(slot=0, missile_id="r/0", state="in_flight", source="maw_boost", is_active=False, bearing_deg=12.0, warning_age_s=4.0)
    pic.enemy_missiles[1] = EnemyMissile(slot=1, missile_id="r/1", state="in_flight", source="rwr_active", is_active=True, bearing_deg=350.0, warning_age_s=2.0)
    pic.own_missiles[0] = OwnMissile(slot=0, state="in_flight", guidance_mode="datalink", is_pitbull=False, kinematics=Kinematics(59.2, 18.0, 32808.4, 0.0, 0.0, 0.0, 1500.0, 2.5, (1500.0, 0.0, 0.0)))
    pic.own_missiles[1] = OwnMissile(slot=1, state="ready")

    base = build_sensor_observation(pic, 4, ACTION_COUNT, 0.1, can_fire_now=True, last_throttle=2, throttle_count=THROTTLE_COUNT, obs_state=SensorObservationState())
    assert base.shape == (100,)
    assert np.all(np.isfinite(base))

    # Permute warning slots (4x5) and own missile slots (4x8) -> SensorAttentionExtractor output MUST be identical
    torch.manual_seed(0)
    ext = SensorAttentionExtractor(obs_dim=100, warn_embed_dim=16, own_embed_dim=32).eval()
    assert ext.features_dim == 96
    perm = base.copy()
    w = perm[SENSOR_WARNING_START:SENSOR_WARNING_END].reshape(SENSOR_WARNING_SLOTS, SENSOR_WARNING_SIZE)
    perm[SENSOR_WARNING_START:SENSOR_WARNING_END] = w[[3, 1, 0, 2]].reshape(-1)
    om = perm[SENSOR_OWN_MISSILE_START:SENSOR_OWN_MISSILE_END].reshape(OWN_MISSILE_SLOTS, OWN_MISSILE_SIZE)
    perm[SENSOR_OWN_MISSILE_START:SENSOR_OWN_MISSILE_END] = om[[2, 0, 3, 1]].reshape(-1)
    with torch.no_grad():
        o1 = ext(torch.from_numpy(base).unsqueeze(0))
        o2 = ext(torch.from_numpy(perm).unsqueeze(0))
    assert torch.allclose(o1, o2, atol=1e-6)

    t_ext = TruthAttentionExtractor(state_dim=134, missile_embed_dim=32).eval()
    assert t_ext.features_dim == 114
    with torch.no_grad():
        assert t_ext(torch.zeros(2, 134)).shape == (2, 114)


def test_3_no_blind_start_50_60nm_and_rwr_at_80nm():
    cfg = load_agent_config(V6_CONFIG_PATH)
    s_cfg = cfg.sensorler.to_sim_world_dict()
    for spec in EXAM_GEOMETRIES_10_SENSOR:
        sc = build_scenario(spec, sensors=True, sensor_config=s_cfg)
        sim = Simulation(sc)
        pkt_b = sim.packet("blue")
        assert len(pkt_b["contacts"]) == 1 and pkt_b["contacts"][0]["tracked"] is True, f"50-60 NM kor basladi: {spec.tag}"
        assert len(pkt_b["rwr"]) == 1, f"RWR bos: {spec.tag}"

    # 80 NM: radar bos ama RWR 110 NM icinde gorur
    spec80 = copy.copy(EXAM_GEOMETRIES_10_SENSOR[0])
    sc80 = build_scenario(spec80, sensors=True, sensor_config=s_cfg)
    sc80["agents"]["red"]["spawn"]["lat"] = 59.0 + 80.0 / 60.0
    pkt80 = Simulation(sc80).packet("blue")
    assert pkt80["contacts"] == []
    assert len(pkt80["rwr"]) == 1


def test_4_dead_reckoning_clamps_30s_trigger_locks_and_own_missile_no_leak():
    pic = Picture(max_missile_slots=4, aircraft_types={"blue": "F16", "red": "F16"}, dead_reckon_max_s=30.0)
    own_kin = dict(lat_deg=59.0, lon_deg=18.0, alt_m=10000.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, tas_mps=300.0, mach=1.0, velocity_ned_mps=[300.0, 0.0, 0.0])
    red_kin = dict(lat_deg=59.5, lon_deg=18.0, alt_m=10000.0, yaw_deg=90.0, pitch_deg=0.0, roll_deg=0.0, tas_mps=300.0, mach=1.0, velocity_ned_mps=[0.0, 300.0, 0.0])
    m_kin = dict(lat_deg=59.2, lon_deg=18.0, alt_m=10000.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, tas_mps=900.0, mach=3.0, velocity_ned_mps=[900.0, 0.0, 0.0])

    def _pkt(tracked: bool, age_s: float):
        return dict(
            own=dict(id="blue", name="B", type="F16", team="blue", health=1, kinematics=own_kin,
                     load_factor_g=1.0, turn_rate_dps=0.0, longitudinal_accel_g=0.0, fuel_kg=3000.0, applied_command={}),
            rwr=[],
            contacts=[dict(id="red", team="red", tracked=tracked, source="radar", age_s=age_s, kinematics=red_kin)],
            weapons=[
                dict(slot=0, id="blue/missile/0", designation="AIM-120C", state="in_flight", request_id=None,
                     target_id="red", flight_time_s=5.0, kinematics=m_kin, guidance_mode="inertial", is_locked=False, is_pitbull=False, outcome=None),
                dict(slot=1, id="blue/missile/1", designation="AIM-120C", state="ready", request_id=None,
                     target_id=None, flight_time_s=None, kinematics=None, guidance_mode="none", is_locked=False, is_pitbull=False, outcome=None),
            ],
            warnings=[],
            events=[],
        )

    pic.update(_pkt(tracked=True, age_s=0.0), 10.0)
    assert can_fire(pic) is True
    lon_0 = pic.enemy_estimated.lon_deg

    # Radar kaybi (age_s=15s): tetik kapanir, enemy_estimated doguya ilerler
    pic.update(_pkt(tracked=False, age_s=15.0), 25.0)
    assert can_fire(pic) is False
    lon_15 = pic.enemy_estimated.lon_deg
    assert lon_15 > lon_0

    # age_s=30s ve age_s=50s ayni noktada donmali (dead_reckon_max_s=30s)
    pic.update(_pkt(tracked=False, age_s=30.0), 40.0)
    lon_30 = pic.enemy_estimated.lon_deg
    obs_30 = build_sensor_observation(pic, 4, ACTION_COUNT, 0.2, can_fire_now=False, last_throttle=2, throttle_count=THROTTLE_COUNT)
    pic.update(_pkt(tracked=False, age_s=50.0), 60.0)
    lon_50 = pic.enemy_estimated.lon_deg
    obs_50 = build_sensor_observation(pic, 4, ACTION_COUNT, 0.2, can_fire_now=False, last_throttle=2, throttle_count=THROTTLE_COUNT)
    assert math.isclose(lon_30, lon_50, rel_tol=0.0, abs_tol=1e-9)
    # Kendi fuze hedef mesafesi de 30s ve 50s'de ayni dead-reckoned konuma gore hesaplanir
    assert math.isclose(float(obs_30[SENSOR_OWN_MISSILE_START + 4]), float(obs_50[SENSOR_OWN_MISSILE_START + 4]), abs_tol=1e-6)


def test_5_gru_episode_boundary_resets_hidden_state():
    torch.manual_seed(0)
    model = build_v6_gru_model(device="cpu", seed=0)
    pol: RecurrentAsymmetricPolicy = model.policy
    pol.eval()

    obs_seq = torch.randn(2, 6, 100)
    obs_seq[:, :, CAN_FIRE_INDEX] = 1.0
    ep_starts = torch.zeros(2, 6)
    ep_starts[:, 3] = 1.0  # 3. adimda yeni bolum basliyor

    h_zero = pol.init_hidden(2, torch.device("cpu"))
    h_garbage = torch.randn_like(h_zero) * 50.0

    with torch.no_grad():
        # Ilk 3 adimdaki gurultu 3. adimdaki reset yuzunden [3..5] ciktilarini HIC etkilememeli
        obs_alt = obs_seq.clone()
        obs_alt[:, :3, :] = torch.randn(2, 3, 100) * 10.0
        d1, h1 = pol.actor_sequence_distribution(obs_seq, h_zero, ep_starts)
        d2, h2 = pol.actor_sequence_distribution(obs_alt, h_garbage, ep_starts)
        # (B=2, T=6) duzlestirilmis -> indeksler t=3,4,5 her batch icin
        p1 = d1.distribution[0].probs.reshape(2, 6, -1)[:, 3:, :]
        p2 = d2.distribution[0].probs.reshape(2, 6, -1)[:, 3:, :]
    assert torch.allclose(p1, p2, atol=1e-6)
    assert torch.allclose(h1, h2, atol=1e-6)


def test_6_asymmetric_critic_never_runs_at_inference():
    model = build_v6_gru_model(device="cpu", seed=0)
    pol: RecurrentAsymmetricPolicy = model.policy

    class _Boom(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError("Kritik test/cikarim sirasinda asla calismamali!")

    pol.critic_extractor = _Boom()
    obs = np.zeros(100, dtype=np.float32)
    obs[CAN_FIRE_INDEX] = 0.0
    act, h_next = pol.predict_action_only(obs, None, deterministic=True)
    assert act.shape == (3,)
    assert act[2] == 0  # tetik kilitliyken ates=0
    assert h_next.shape == (1, 1, 128)


def test_7_v6_bc_gru_train_save_reload_and_controller(tmp_path):
    cfg = load_agent_config(V6_CONFIG_PATH)
    rng = np.random.default_rng(11)
    n = 160
    obs = rng.normal(0.0, 0.4, size=(n, 100)).astype(np.float32)
    obs[:, CAN_FIRE_INDEX] = (rng.random(n) > 0.3).astype(np.float32)
    acts = np.stack([
        rng.integers(0, ACTION_COUNT, size=n),
        rng.integers(0, THROTTLE_COUNT, size=n),
        ((obs[:, CAN_FIRE_INDEX] > 0.5) & (rng.random(n) > 0.7)).astype(np.int64),
    ], axis=1)
    cf = obs[:, CAN_FIRE_INDEX] > 0.5
    ep_starts = np.zeros(n, dtype=bool)
    ep_starts[0] = True
    ep_starts[80] = True

    npz = tmp_path / "toy_v6.npz"
    np.savez_compressed(npz, obs=obs, actions=acts, can_fire=cf, episode_starts=ep_starts)
    out_zip = tmp_path / "bc_v6_toy.zip"
    train_bc_model(npz, out_zip, epochs=2, save_epochs=(1, 2), device="cpu", seed=0, cfg=cfg)
    assert out_zip.is_file()
    assert (tmp_path / "bc_v6_toy_ep1.zip").is_file()
    assert is_recurrent_model(out_zip) is True

    # Gercek bvr-sim sensors=True oturumunda V5ModelController 50 tick sorunsuz ucmali
    sc = build_scenario(EXAM_GEOMETRIES_10_SENSOR[0], duration_s=30.0, sensors=True, sensor_config=cfg.sensorler.to_sim_world_dict())
    cb = V5ModelController("blue", out_zip, deterministic=True, record_insights=True)
    cr = V5ModelController("red", out_zip, deterministic=True, record_insights=False)
    sess = Session(sc, {"blue": cb, "red": cr}, recorder=None)
    sess.start()
    for _ in range(30):
        if sess.is_over:
            break
        sess.step()
    sess.finish()
    assert cb.is_recurrent is True
    assert sum(cb.action_counter.values()) >= 1


def test_8_v6_env_and_recurrent_asymmetric_ppo_warmup_and_train():
    cfg = load_agent_config(V6_CONFIG_PATH)
    cfg.ortam.azami_ucus_suresi_sn = 60.0
    env = V5CombatEnv(seed=0, config=cfg)
    obs_dict, _ = env.reset(seed=0)
    assert set(obs_dict.keys()) == {"obs", "state"}
    assert obs_dict["obs"].shape == (100,)
    assert obs_dict["state"].shape == (134,)
    assert np.all(np.isfinite(obs_dict["obs"])) and np.all(np.isfinite(obs_dict["state"]))
    obs2, rew, term, trunc, _ = env.step(np.array([4, 2, 0], dtype=np.int64))
    assert obs2["obs"].shape == (100,) and np.isfinite(rew)
    env.close()

    vec = DummyVecEnv([lambda: V5CombatEnv(seed=1, config=cfg)])
    model = RecurrentKLAsymmetricPPO(
        RecurrentAsymmetricPolicy,
        vec,
        bc_policy=None,
        kl_beta_start=0.02,
        kl_decay_steps=100,
        seq_len=4,
        n_steps=8,
        batch_size=8,
        n_epochs=2,
        policy_kwargs=dict(gru_hidden_size=32, pi_net=(32,), vf_net=(32,), asymmetric_critic=True),
        device="cpu",
        seed=0,
    )
    ref = copy.deepcopy(model.policy).eval()
    for p in ref.parameters():
        p.requires_grad = False
    model.bc_policy = ref

    # Asama 2: Aktor + GRU donuk, Kritik guncellenir
    before_gru = [p.detach().clone() for p in model.policy.gru.parameters()]
    before_vf = [p.detach().clone() for p in model.policy.vf_mlp.parameters()]
    model.policy.set_actor_trainable(False)
    model.learn(total_timesteps=8, reset_num_timesteps=True)
    for b, a in zip(before_gru, model.policy.gru.parameters()):
        assert torch.allclose(b, a, atol=0.0), "Asama 2'de GRU agirligi degisti!"
    assert any(not torch.allclose(b, a, atol=1e-7) for b, a in zip(before_vf, model.policy.vf_mlp.parameters()))

    # Asama 3: Aktor + GRU + Kritik + KL-capasi hepsi temiz guncellenir
    model.policy.set_actor_trainable(True)
    model.learn(total_timesteps=8, reset_num_timesteps=True)
    assert any(not torch.allclose(b, a, atol=1e-7) for b, a in zip(before_gru, model.policy.gru.parameters()))
    vec.close()
