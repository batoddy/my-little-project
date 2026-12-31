"""ajan_v5.0 cekirdek birim testleri: tam-1 gozlem, Attention Pooling permutasyon degismezligi,
1-2-3 + PBRS teleskop toplami, tetik maskesi ve insight.py gradyan uyumu."""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from bvr_pilots.geometry import Kinematics
from bvr_pilots.picture import EnemyMissile, OwnMissile, Picture
from bvr_pilots.profiles import aircraft_profile
from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NAMES, ACTION_NVEC, THROTTLE_COUNT, THROTTLE_NAMES
from otopilot_agent.env.observation import (
    CAN_FIRE_INDEX,
    ENEMY_MISSILE_END,
    ENEMY_MISSILE_SIZE,
    ENEMY_MISSILE_SLOTS,
    ENEMY_MISSILE_START,
    OWN_MISSILE_END,
    OWN_MISSILE_SIZE,
    OWN_MISSILE_SLOTS,
    OWN_MISSILE_START,
    ObservationState,
    build_observation,
    observation_feature_names,
    observation_size,
)
from otopilot_agent.env.reward import V5RewardConfig, compute_step_reward, specific_energy_potential
from otopilot_agent.training.insight import decision_insights, insight_columns
from otopilot_agent.training.policy import MaskedActorCriticPolicy, MissileAttentionExtractor


def _make_dummy_picture() -> Picture:
    pic = Picture(max_missile_slots=4, aircraft_types={"blue": "F16", "red": "F16"})
    pic.own_id = "blue"
    pic.enemy_id = "red"
    pic.profile = aircraft_profile("F16")
    pic.enemy_profile = aircraft_profile("F16")
    pic.time_s = 40.0
    pic.own = Kinematics(
        lat_deg=59.0, lon_deg=18.0, altitude_ft=32808.4,
        heading_deg=10.0, pitch_deg=0.0, roll_deg=15.0,
        tas_kt=588.6, mach=1.02, velocity_ned_kt=(580.0, 100.0, 0.0),
    )
    pic.combat_altitude_ft = 32808.4
    pic.enemy = Kinematics(
        lat_deg=59.5, lon_deg=18.1, altitude_ft=32808.4,
        heading_deg=195.0, pitch_deg=0.0, roll_deg=-10.0,
        tas_kt=572.7, mach=1.00, velocity_ned_kt=(-560.0, -120.0, 0.0),
    )
    pic.range_2d_nm = 30.0
    pic.range_3d_nm = 30.0
    pic.ata_deg = 12.0
    pic.ta_deg = -18.0
    pic.closure_kt = 1140.0

    # 2 dusman fuzesi + 2 kendi fuzem
    pic.enemy_missiles[0] = EnemyMissile(
        slot=0, missile_id="red/missile/0", state="in_flight", is_active=True, flight_time_s=22.0,
        kinematics=Kinematics(59.2, 18.02, 32808.4, 185.0, 0.0, 0.0, 1402.0, 2.4, (-1400.0, -80.0, 0.0)),
        acceleration_kt_s=-15.0,
    )
    pic.enemy_missiles[1] = EnemyMissile(
        slot=1, missile_id="red/missile/1", state="in_flight", is_active=False, flight_time_s=6.0,
        kinematics=Kinematics(59.4, 18.08, 32808.4, 190.0, 0.0, 0.0, 1806.0, 3.1, (-1800.0, -150.0, 0.0)),
        acceleration_kt_s=120.0,
    )
    pic.own_missiles[0] = OwnMissile(
        slot=0, state="in_flight", guidance_mode="seeker", is_pitbull=True, flight_time_s=30.0,
        kinematics=Kinematics(59.35, 18.05, 32808.4, 5.0, 0.0, 0.0, 1201.5, 2.0, (1200.0, 60.0, 0.0)),
    )
    pic.own_missiles[1] = OwnMissile(
        slot=1, state="in_flight", guidance_mode="datalink", is_pitbull=False, flight_time_s=10.0,
        kinematics=Kinematics(59.15, 18.02, 32808.4, 12.0, 0.0, 0.0, 1604.5, 2.8, (1600.0, 120.0, 0.0)),
    )
    pic.own_missiles[2] = OwnMissile(slot=2, state="ready")
    pic.own_missiles[3] = OwnMissile(slot=3, state="ready")
    return pic


def test_tam1_observation_shape_and_state():
    assert observation_size(ACTION_COUNT, THROTTLE_COUNT) == 129
    names = observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
    assert len(names) == 129
    assert names[CAN_FIRE_INDEX][1] == "ben: tetik_acik_mi"

    pic = _make_dummy_picture()
    st = ObservationState()
    st.update(pic)
    # 2 saniye sonra dusman 10 derece donmus olsun -> 5 deg/s
    pic.time_s = 42.0
    pic.enemy.heading_deg = 205.0
    obs = build_observation(
        pic, last_action=4, action_count=ACTION_COUNT, time_fraction=0.1,
        cooldown_fraction=0.5, can_fire_now=True, fire_confirm_fraction=0.5,
        last_throttle=2, throttle_count=THROTTLE_COUNT, obs_state=st,
    )
    assert obs.shape == (129,)
    assert np.all(np.isfinite(obs))
    assert obs[CAN_FIRE_INDEX] == 1.0
    # dusman_donus_hizi index = 15 + 11 = 26 -> 5.0 / 20.0 = 0.25
    assert math.isclose(float(obs[26]), 0.25, rel_tol=1e-5)


def test_attention_extractor_permutation_invariance_and_empty_mask():
    torch.manual_seed(0)
    obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(129,), dtype=np.float32)
    ext = MissileAttentionExtractor(obs_space, missile_embed_dim=32)
    ext.eval()
    assert ext.features_dim == 109

    pic = _make_dummy_picture()
    base = build_observation(pic, 4, ACTION_COUNT, 0.1, can_fire_now=True, last_throttle=2, throttle_count=THROTTLE_COUNT)

    # Permute enemy missile slots (4x13) and own missile slots (4x8)
    perm = base.copy()
    em = perm[ENEMY_MISSILE_START:ENEMY_MISSILE_END].reshape(ENEMY_MISSILE_SLOTS, ENEMY_MISSILE_SIZE)
    perm[ENEMY_MISSILE_START:ENEMY_MISSILE_END] = em[[3, 1, 0, 2]].reshape(-1)
    om = perm[OWN_MISSILE_START:OWN_MISSILE_END].reshape(OWN_MISSILE_SLOTS, OWN_MISSILE_SIZE)
    perm[OWN_MISSILE_START:OWN_MISSILE_END] = om[[2, 0, 3, 1]].reshape(-1)

    with torch.no_grad():
        out_base = ext(torch.tensor(base).unsqueeze(0))
        out_perm = ext(torch.tensor(perm).unsqueeze(0))
    assert out_base.shape == (1, 109)
    assert torch.allclose(out_base, out_perm, atol=1e-6), f"Max diff: {(out_base - out_perm).abs().max().item()}"

    # Empty missile slots -> finite and exact 0 in pooled context
    empty = base.copy()
    empty[ENEMY_MISSILE_START:ENEMY_MISSILE_END] = 0.0
    empty[OWN_MISSILE_START:OWN_MISSILE_END] = 0.0
    with torch.no_grad():
        out_empty = ext(torch.tensor(empty).unsqueeze(0))
    assert torch.isfinite(out_empty).all()
    assert torch.allclose(out_empty[:, 45:], torch.zeros(1, 64), atol=1e-7)


def test_masked_policy_and_insight_gradients():
    class _DummyEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(129,), dtype=np.float32)
            self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

        def reset(self, seed=None, options=None):
            return np.zeros(129, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(129, dtype=np.float32), 0.0, True, False, {}

    model = PPO(
        MaskedActorCriticPolicy,
        _DummyEnv(),
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.SiLU),
        device="cpu",
    )
    pic = _make_dummy_picture()
    obs_unlocked = build_observation(pic, 4, ACTION_COUNT, 0.2, can_fire_now=True, last_throttle=2, throttle_count=THROTTLE_COUNT)
    obs_locked = obs_unlocked.copy()
    obs_locked[CAN_FIRE_INDEX] = 0.0

    batch = np.stack([obs_unlocked, obs_locked], axis=0)
    ins = decision_insights(model, batch)
    assert ins["fire_probability"][1] == 0.0, "Tetik kilitliyken P(at) sifir olmali"
    assert ins["fire_probability"][0] > 0.0
    for head in ("manevra", "itki", "ateş", "beklenti"):
        arr = ins["importance"][head]
        assert arr.shape == (2, 129)
        assert np.all(np.isfinite(arr))
        assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-5)

    names = observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
    cols_unlocked = insight_columns(ins, 0, names, is_fire_unlocked=True)
    cols_locked = insight_columns(ins, 1, names, is_fire_unlocked=False)
    assert cols_locked["agent_fire_inputs_text"] == "tetik kilitli"
    assert "%" in cols_unlocked["agent_maneuver_inputs_text"]


def test_v5_reward_pbrs_telescope_and_terminals():
    cfg = V5RewardConfig()
    pic = _make_dummy_picture()

    # 1. PBRS telescope sum: gercek bitiste (terminated) sum gamma^t (gamma*Phi_{t+1} - Phi_t) == -Phi_0
    alts = [32808.4, 32500.0, 31000.0, 33000.0, 32000.0]
    speeds = [580.0, 620.0, 500.0, 650.0, 590.0]
    phi0 = specific_energy_potential(alts[0], speeds[0], cfg)
    phi = phi0
    discounted_pbrs = 0.0
    for t in range(len(alts)):
        is_over = (t == len(alts) - 1)
        pic.own.altitude_ft = alts[t]
        pic.own.velocity_ned_kt = (speeds[t], 0.0, 0.0)
        pic.own.mach = 1.0
        parts, phi = compute_step_reward(
            phi_before=phi, picture_after=pic,
            is_agent_down=False, is_enemy_down=is_over, is_episode_over=is_over, cfg=cfg,
        )
        discounted_pbrs += (cfg.gamma ** t) * parts["pbrs_enerji"]
    assert math.isclose(discounted_pbrs, -phi0, abs_tol=1e-12), f"Telescope mismatch: {discounted_pbrs} vs {-phi0}"
    assert phi == 0.0

    # 2. Terminal payoffs, truncation PBRS (Phi sifirlanmaz!) & missile_value only on win
    p_win, phi_win = compute_step_reward(phi_before=0.05, picture_after=pic, is_agent_down=False, is_enemy_down=True, is_episode_over=True, cfg=cfg)
    assert math.isclose(p_win["vurma"], 1.00)
    assert math.isclose(p_win["fuze_tasarrufu"], 2 * 0.04)  # 2 ready missiles
    assert phi_win == 0.0

    p_trade, phi_tr = compute_step_reward(phi_before=0.05, picture_after=pic, is_agent_down=True, is_enemy_down=True, is_episode_over=True, cfg=cfg)
    assert math.isclose(p_trade["takas"], cfg.trade)
    assert p_trade["fuze_tasarrufu"] == 0.0
    assert phi_tr == 0.0

    p_loss, phi_lo = compute_step_reward(phi_before=0.05, picture_after=pic, is_agent_down=True, is_enemy_down=False, is_episode_over=True, cfg=cfg)
    assert math.isclose(p_loss["vurulma"], cfg.hit)
    assert p_loss["fuze_tasarrufu"] == 0.0
    assert phi_lo == 0.0

    p_draw, phi_dr = compute_step_reward(phi_before=0.05, picture_after=pic, is_agent_down=False, is_enemy_down=False, is_episode_over=True, cfg=cfg)
    assert math.isclose(p_draw["vuramama"], cfg.no_kill)
    assert phi_dr > 0.0, "Sure dolumunda (truncation) Phi sifirlanmamali"

    # 3. Pitbull + zikzak odul/ceza kontrolu
    p_ev, _ = compute_step_reward(
        phi_before=0.05, picture_after=pic, is_agent_down=False, is_enemy_down=False,
        is_episode_over=False, new_pitbull_count=1, is_turn_reversal=True, cfg=cfg,
    )
    assert math.isclose(p_ev["pitbull"], cfg.pitbull_bonus)
    assert math.isclose(p_ev["zikzak"], cfg.turn_reversal)

    # 3. Low energy penalty only below 0.50 Mach
    pic.own.mach = 0.45
    p_low, _ = compute_step_reward(phi_before=0.05, picture_after=pic, is_agent_down=False, is_enemy_down=False, is_episode_over=False, cfg=cfg)
    assert math.isclose(p_low["dusuk_enerji"], -0.004)
    pic.own.mach = 0.85
    p_ok, _ = compute_step_reward(phi_before=0.05, picture_after=pic, is_agent_down=False, is_enemy_down=False, is_episode_over=False, cfg=cfg)
    assert p_ok["dusuk_enerji"] == 0.0


def test_bc_train_save_and_reload(tmp_path):
    from otopilot_agent.training.train_bc import train_bc_model

    rng = np.random.default_rng(7)
    n = 128
    obs = rng.normal(0.0, 0.5, size=(n, 129)).astype(np.float32)
    obs[:, CAN_FIRE_INDEX] = (rng.random(n) > 0.3).astype(np.float32)
    acts = np.stack([
        rng.integers(0, ACTION_COUNT, size=n),
        rng.integers(0, THROTTLE_COUNT, size=n),
        ((obs[:, CAN_FIRE_INDEX] > 0.5) & (rng.random(n) > 0.7)).astype(np.int64),
    ], axis=1)
    can_fire = obs[:, CAN_FIRE_INDEX] > 0.5

    npz_path = tmp_path / "toy.npz"
    np.savez_compressed(npz_path, obs=obs, actions=acts, can_fire=can_fire)

    out_zip = tmp_path / "bc_toy.zip"
    train_bc_model(npz_path, out_zip, epochs=3, save_epochs=(1, 3), batch_size=32, device="cpu", seed=0)
    assert out_zip.is_file()
    assert (tmp_path / "bc_toy_ep1.zip").is_file()
    assert (tmp_path / "bc_toy_ep3.zip").is_file()

    reloaded = PPO.load(str(out_zip), device="cpu")
    ins = decision_insights(reloaded, obs[:4])
    assert ins["maneuver_probabilities"].shape == (4, ACTION_COUNT)
    assert np.all(np.isfinite(ins["importance"]["manevra"]))


def test_v5_env_and_kl_ppo_warmup():
    import copy
    from stable_baselines3.common.vec_env import DummyVecEnv
    from otopilot_agent.env.combat_env import V5CombatEnv
    from otopilot_agent.training.train_ppo import KLAnchoredPPO, set_actor_trainable

    env = V5CombatEnv(seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (129,)
    assert np.all(np.isfinite(obs))
    obs2, rew, term, trunc, info2 = env.step(np.array([4, 2, 0], dtype=np.int64))
    assert obs2.shape == (129,)
    assert np.isfinite(rew)
    env.close()

    vec = DummyVecEnv([lambda: V5CombatEnv(seed=1)])
    model = KLAnchoredPPO(
        MaskedActorCriticPolicy,
        vec,
        bc_policy=None,
        kl_beta_start=0.02,
        kl_decay_steps=100,
        n_steps=8,
        batch_size=4,
        n_epochs=2,
        policy_kwargs=dict(net_arch=dict(pi=[32, 32], vf=[32, 32]), activation_fn=torch.nn.SiLU, share_features_extractor=False),
        device="cpu",
        seed=0,
    )
    ref = copy.deepcopy(model.policy)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    model.bc_policy = ref

    # Aktor donukken (Asama 2) aktor agirliklari degismemeli, kritik guncellenmeli
    before_pi = [p.detach().clone() for p in model.policy.mlp_extractor.policy_net.parameters()]
    before_vf = [p.detach().clone() for p in model.policy.mlp_extractor.value_net.parameters()]
    set_actor_trainable(model.policy, False)
    model.learn(total_timesteps=8, reset_num_timesteps=True)
    for b, a in zip(before_pi, model.policy.mlp_extractor.policy_net.parameters()):
        assert torch.allclose(b, a, atol=0.0), "Asama 2'de aktor agirligi degisti!"
    assert any(not torch.allclose(b, a, atol=1e-7) for b, a in zip(before_vf, model.policy.mlp_extractor.value_net.parameters()))

    # Aktor acikken (Asama 3) KL-capasi ile adim temiz calismali
    set_actor_trainable(model.policy, True)
    model.learn(total_timesteps=8, reset_num_timesteps=True)
    vec.close()


def test_elo_solver_ordering_and_anchor():
    from otopilot_agent.eval.elo import solve_elo

    names = ["cpp:standart_skate", "strong", "weak"]
    results = [
        {"blue": "strong", "red": "cpp:standart_skate", "score_b": 1.0},
        {"blue": "cpp:standart_skate", "red": "strong", "score_b": 0.0},
        {"blue": "cpp:standart_skate", "red": "weak", "score_b": 1.0},
        {"blue": "weak", "red": "cpp:standart_skate", "score_b": 0.0},
        {"blue": "strong", "red": "weak", "score_b": 1.0},
    ]
    elos = solve_elo(names, results, anchor_name="cpp:standart_skate", anchor_rating=1500.0)
    assert math.isclose(elos["cpp:standart_skate"], 1500.0, abs_tol=0.1)
    assert elos["strong"] > elos["cpp:standart_skate"] > elos["weak"]



