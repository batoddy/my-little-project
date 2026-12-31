r"""Moduler BC (Behavior Cloning) egiticisi:
  - v5 (MLP, 129 girdi)  -> MaskedActorCriticPolicy (.zip)
  - v6 (GRU, 100 girdi)  -> RecurrentAsymmetricPolicy (.zip, sekansli BC, episode_starts sinirli)

Ornek kullanim (workspace-sade klasorunden):
  # v6 sensorlu GRU ana BC:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml `
      --data ajanlar\ajan_v6\bc_data\main_standart_skate.npz `
      --out ajanlar\ajan_v6\models\bc_init.zip --epochs 30

  # v6 6'li sensorlu GRU IOSM (ep3, ep10, ep25):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml `
      --all-iosm-dir ajanlar\ajan_v6\bc_data --out-dir ajanlar\ajan_v6\models\iosm --epochs 25 --save-epochs 3,10,25
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from torch.utils.data import DataLoader, TensorDataset

from otopilot_agent.env.actions import ACTION_COUNT, ACTION_NVEC, THROTTLE_COUNT
from otopilot_agent.env.config import AgentConfig, load_agent_config
from otopilot_agent.env.observation import observation_size
from otopilot_agent.env.observation_sensor import sensor_observation_size, truth_state_size
from otopilot_agent.env.scenarios import CPP_PRESETS
from otopilot_agent.training.policy import MaskedActorCriticPolicy
from otopilot_agent.training.policy_gru import RecurrentAsymmetricPolicy
from otopilot_agent.training.recurrent_ppo import RecurrentKLAsymmetricPPO


class _StubV5Env(gym.Env):
    """v5 (129 -> [9, 3, 2]) SB3 PPO kurulumu icin hafif ortam."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(observation_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

    def reset(self, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}


class _StubV6Env(gym.Env):
    """v6 (Dict obs=100, state=134 -> [9, 3, 2]) RecurrentKLAsymmetricPPO kurulumu icin hafif ortam."""

    def __init__(self, asymmetric: bool = True):
        obs_dim = sensor_observation_size(ACTION_COUNT, THROTTLE_COUNT)
        st_dim = truth_state_size(ACTION_COUNT, THROTTLE_COUNT)
        if asymmetric:
            self.observation_space = gym.spaces.Dict(
                {
                    "obs": gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
                    "state": gym.spaces.Box(-np.inf, np.inf, shape=(st_dim,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

    def reset(self, seed=None, options=None):
        if isinstance(self.observation_space, gym.spaces.Dict):
            return {k: np.zeros(sp.shape, dtype=np.float32) for k, sp in self.observation_space.spaces.items()}, {}
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        obs, _ = self.reset()
        return obs, 0.0, True, False, {}


def build_v5_ppo_model(device: str = "auto", seed: int = 0) -> PPO:
    """ajan_v5 MLP mimarisiyle taze PPO nesnesi olusturur."""
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        activation_fn=torch.nn.SiLU,
        share_features_extractor=False,
    )
    model = PPO(
        MaskedActorCriticPolicy,
        _StubV5Env(),
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.004,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=device,
    )
    model.policy.throttle_entropy_scale = 0.15
    model.policy.fire_entropy_scale = 0.05
    return model


def build_v6_gru_model(cfg: AgentConfig | None = None, device: str = "auto", seed: int = 0) -> RecurrentKLAsymmetricPPO:
    """ajan_v6 GRU(128) + Asimetrik Kritik mimarisiyle taze RecurrentKLAsymmetricPPO nesnesi olusturur."""
    gru_hidden = cfg.ag_mimarisi.gru_gizli_boyut if cfg else 128
    pi_net = cfg.ag_mimarisi.aktor_katmanlari if cfg else (256, 256)
    vf_net = cfg.ag_mimarisi.kritik_katmanlari if cfg else (256, 256)
    asym = cfg.ag_mimarisi.asimetrik_kritik if cfg else True
    seq_len = cfg.ag_mimarisi.gru_sekans_uzunlugu_adim if cfg else 32
    model = RecurrentKLAsymmetricPPO(
        RecurrentAsymmetricPolicy,
        _StubV6Env(asymmetric=asym),
        seq_len=seq_len,
        learning_rate=1.5e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.002,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(gru_hidden_size=gru_hidden, pi_net=pi_net, vf_net=vf_net, asymmetric_critic=asym),
        seed=seed,
        device=device,
    )
    model.policy.throttle_entropy_scale = 0.15
    model.policy.fire_entropy_scale = 0.05
    return model


def _loss_from_logits(turn_logits, thr_logits, fire_logits, act_flat, cf_flat, fire_pos_weight: float, valid_mask=None):
    if valid_mask is not None:
        turn_logits = turn_logits[valid_mask]
        thr_logits = thr_logits[valid_mask]
        fire_logits = fire_logits[valid_mask]
        act_flat = act_flat[valid_mask]
        cf_flat = cf_flat[valid_mask]

    loss_turn = F.cross_entropy(turn_logits, act_flat[:, 0])
    loss_thr = F.cross_entropy(thr_logits, act_flat[:, 1])

    unlocked = cf_flat.bool()
    if unlocked.any():
        weights = torch.tensor([1.0, fire_pos_weight], device=turn_logits.device, dtype=fire_logits.dtype)
        loss_fire = F.cross_entropy(fire_logits[unlocked], act_flat[unlocked, 2], weight=weights)
    else:
        loss_fire = torch.zeros((), device=turn_logits.device)

    total_loss = loss_turn + 0.35 * loss_thr + 0.50 * loss_fire
    with torch.no_grad():
        turn_acc = (turn_logits.argmax(dim=1) == act_flat[:, 0]).float().mean().item()
        thr_acc = (thr_logits.argmax(dim=1) == act_flat[:, 1]).float().mean().item()
        if unlocked.any():
            f_pred = fire_logits[unlocked].argmax(dim=1)
            f_true = act_flat[unlocked, 2]
            fire_acc = (f_pred == f_true).float().mean().item()
            pos_mask = f_true == 1
            fire_rec = (f_pred[pos_mask] == 1).float().mean().item() if pos_mask.any() else 1.0
        else:
            fire_acc, fire_rec = 1.0, 1.0
    return total_loss, turn_acc, thr_acc, fire_acc, fire_rec


def _slice_episodes_to_chunks(obs: np.ndarray, actions: np.ndarray, can_fire: np.ndarray, ep_starts: np.ndarray, seq_len: int):
    """Bolumleri seq_len uzunlugunda bloklara keser (eksik son parca 0-pad + valid_mask)."""
    starts = list(np.flatnonzero(ep_starts))
    if not starts or starts[0] != 0:
        starts = [0] + starts
    starts.append(len(obs))

    o_list, a_list, c_list, e_list, m_list = [], [], [], [], []
    obs_dim = obs.shape[1]
    for i in range(len(starts) - 1):
        s, e = starts[i], starts[i + 1]
        for pos in range(s, e, seq_len):
            end = min(pos + seq_len, e)
            length = end - pos
            o_blk = np.zeros((seq_len, obs_dim), dtype=np.float32)
            a_blk = np.zeros((seq_len, 3), dtype=np.int64)
            c_blk = np.zeros((seq_len,), dtype=bool)
            es_blk = np.zeros((seq_len,), dtype=np.float32)
            v_blk = np.zeros((seq_len,), dtype=bool)
            o_blk[:length] = obs[pos:end]
            a_blk[:length] = actions[pos:end]
            c_blk[:length] = can_fire[pos:end]
            es_blk[0] = 1.0
            v_blk[:length] = True
            o_list.append(o_blk)
            a_list.append(a_blk)
            c_list.append(c_blk)
            e_list.append(es_blk)
            m_list.append(v_blk)
    return np.stack(o_list), np.stack(a_list), np.stack(c_list), np.stack(e_list), np.stack(m_list)


def train_bc_gru_model(
    data_path: Path,
    out_path: Path,
    *,
    cfg: AgentConfig | None = None,
    epochs: int = 25,
    save_epochs: tuple[int, ...] = (),
    batch_chunks: int = 32,
    seq_len: int = 64,
    lr: float = 1e-3,
    fire_pos_weight: float = 3.0,
    val_ratio: float = 0.10,
    device: str = "auto",
    seed: int = 0,
) -> Path:
    """v6 GRU(128) aktoru icin sekansli BC egitimi (episode_starts sinirli)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    loaded = np.load(data_path, allow_pickle=False)
    obs = loaded["obs"].astype(np.float32)
    actions = loaded["actions"].astype(np.int64)
    can_fire = loaded["can_fire"].astype(bool)
    ep_starts = loaded["episode_starts"].astype(bool) if "episode_starts" in loaded.files else np.zeros(len(obs), dtype=bool)
    if not np.any(ep_starts):
        ep_starts[0] = True

    c_obs, c_act, c_cf, c_es, c_val = _slice_episodes_to_chunks(obs, actions, can_fire, ep_starts, seq_len=seq_len)
    n_chunks = len(c_obs)
    perm = np.random.permutation(n_chunks)
    n_va = max(1, int(n_chunks * val_ratio))
    va_idx, tr_idx = perm[:n_va], perm[n_va:] if n_chunks > 1 else perm[:1]

    tr_ds = TensorDataset(*(torch.from_numpy(x[tr_idx]) for x in (c_obs, c_act, c_cf, c_es, c_val)))
    va_ds = TensorDataset(*(torch.from_numpy(x[va_idx]) for x in (c_obs, c_act, c_cf, c_es, c_val)))
    tr_loader = DataLoader(tr_ds, batch_size=batch_chunks, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_chunks * 2, shuffle=False)

    model = build_v6_gru_model(cfg=cfg, device=device, seed=seed)
    policy: RecurrentAsymmetricPolicy = model.policy
    dev = model.device

    actor_params = (
        list(policy.actor_extractor.parameters())
        + list(policy.gru.parameters())
        + list(policy.gru_norm.parameters())
        + list(policy.pi_mlp.parameters())
        + list(policy.action_net.parameters())
    )
    optimizer = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_set = set(save_epochs)
    t0 = time.time()
    print(f"[BC-GRU Egitim] veri={data_path.name} ({len(obs):,} karar, {n_chunks} serit x {seq_len}) | cihaz={dev}", flush=True)

    for ep in range(1, epochs + 1):
        policy.train()
        tr_loss_sum, tr_batches = 0.0, 0
        for ob, ac, cf, es, vm in tr_loader:
            ob, ac, cf, es, vm = ob.to(dev), ac.to(dev), cf.to(dev), es.to(dev), vm.to(dev)
            h0 = policy.init_hidden(ob.shape[0], dev)
            dist, _ = policy.actor_sequence_distribution(ob, h0, es)
            d_t, d_th, d_f = dist.distribution
            loss, _, _, _, _ = _loss_from_logits(
                d_t.logits, d_th.logits, d_f.logits, ac.reshape(-1, 3), cf.reshape(-1), fire_pos_weight, vm.reshape(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            optimizer.step()
            tr_loss_sum += loss.item()
            tr_batches += 1
        scheduler.step()

        policy.eval()
        va_loss_sum = va_t = va_th = va_f = va_fr = 0.0
        va_batches = 0
        with torch.no_grad():
            for ob, ac, cf, es, vm in va_loader:
                ob, ac, cf, es, vm = ob.to(dev), ac.to(dev), cf.to(dev), es.to(dev), vm.to(dev)
                h0 = policy.init_hidden(ob.shape[0], dev)
                dist, _ = policy.actor_sequence_distribution(ob, h0, es)
                d_t, d_th, d_f = dist.distribution
                loss, ta, tha, fa, fr = _loss_from_logits(
                    d_t.logits, d_th.logits, d_f.logits, ac.reshape(-1, 3), cf.reshape(-1), fire_pos_weight, vm.reshape(-1)
                )
                va_loss_sum += loss.item()
                va_t += ta
                va_th += tha
                va_f += fa
                va_fr += fr
                va_batches += 1

        vb = max(1, va_batches)
        if ep == 1 or ep % 5 == 0 or ep in save_set or ep == epochs:
            print(
                f"  ep {ep:2d}/{epochs} | tr_loss={tr_loss_sum/max(1,tr_batches):.4f} val_loss={va_loss_sum/vb:.4f} | "
                f"val acc: donus={100*va_t/vb:5.1f}% itki={100*va_th/vb:5.1f}% ates={100*va_f/vb:5.1f}% (recall={100*va_fr/vb:5.1f}%) | {time.time()-t0:.1f}s",
                flush=True,
            )
        if ep in save_set:
            ckpt = Path(f"{out_path.with_suffix('')}_ep{ep}.zip")
            model.save(str(ckpt))
            print(f"    -> ara kayit: {ckpt}", flush=True)

    model.save(str(out_path))
    out_path.with_suffix(".bc_meta.json").write_text(
        json.dumps(
            {
                "arch": "gru",
                "data": str(data_path),
                "epochs": epochs,
                "seq_len": seq_len,
                "transitions": int(len(obs)),
                "val_turn_acc": round(va_t / vb, 4),
                "val_throttle_acc": round(va_th / vb, 4),
                "val_fire_acc": round(va_f / vb, 4),
                "val_fire_recall": round(va_fr / vb, 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  Final GRU model: {out_path}\n", flush=True)
    return out_path


def train_bc_model(
    data_path: Path,
    out_path: Path,
    epochs: int = 25,
    save_epochs: tuple[int, ...] = (),
    batch_size: int = 512,
    lr: float = 1e-3,
    fire_pos_weight: float = 3.0,
    val_ratio: float = 0.10,
    device: str = "auto",
    seed: int = 0,
    cfg: AgentConfig | None = None,
) -> Path:
    loaded = np.load(data_path, allow_pickle=False)
    obs = loaded["obs"].astype(np.float32)
    use_gru = (cfg is not None and cfg.ag_mimarisi.mimari_tipi == "gru") or (
        obs.shape[1] == sensor_observation_size(ACTION_COUNT, THROTTLE_COUNT)
    )
    if use_gru:
        return train_bc_gru_model(
            data_path,
            out_path,
            cfg=cfg,
            epochs=epochs,
            save_epochs=save_epochs,
            lr=lr,
            fire_pos_weight=fire_pos_weight,
            val_ratio=val_ratio,
            device=device,
            seed=seed,
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    actions = loaded["actions"].astype(np.int64)
    can_fire = loaded["can_fire"].astype(bool)

    n = len(obs)
    perm = np.random.permutation(n)
    n_val = max(1, int(n * val_ratio))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_ds = TensorDataset(torch.from_numpy(obs[tr_idx]), torch.from_numpy(actions[tr_idx]), torch.from_numpy(can_fire[tr_idx]))
    va_ds = TensorDataset(torch.from_numpy(obs[val_idx]), torch.from_numpy(actions[val_idx]), torch.from_numpy(can_fire[val_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

    model = build_v5_ppo_model(device=device, seed=seed)
    policy = model.policy
    dev = model.device

    actor_params = (
        list(policy.pi_features_extractor.parameters())
        + list(policy.mlp_extractor.policy_net.parameters())
        + list(policy.action_net.parameters())
    )
    optimizer = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_set = set(save_epochs)
    t0 = time.time()
    print(f"[BC Egitim] veri={data_path.name} ({n:,} karar, tr={len(tr_idx):,}, val={len(val_idx):,}) | cihaz={dev}", flush=True)

    for ep in range(1, epochs + 1):
        policy.train()
        tr_loss_sum, tr_batches = 0.0, 0
        for ob, ac, cf in tr_loader:
            ob, ac, cf = ob.to(dev), ac.to(dev), cf.to(dev)
            d_t, d_th, d_f = policy.get_distribution(ob).distribution
            loss, _, _, _, _ = _loss_from_logits(d_t.logits, d_th.logits, d_f.logits, ac, cf, fire_pos_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            optimizer.step()
            tr_loss_sum += loss.item()
            tr_batches += 1
        scheduler.step()

        policy.eval()
        va_loss_sum = va_t = va_th = va_f = va_fr = 0.0
        va_batches = 0
        with torch.no_grad():
            for ob, ac, cf in va_loader:
                ob, ac, cf = ob.to(dev), ac.to(dev), cf.to(dev)
                d_t, d_th, d_f = policy.get_distribution(ob).distribution
                loss, ta, tha, fa, fr = _loss_from_logits(d_t.logits, d_th.logits, d_f.logits, ac, cf, fire_pos_weight)
                va_loss_sum += loss.item()
                va_t += ta
                va_th += tha
                va_f += fa
                va_fr += fr
                va_batches += 1

        vb = max(1, va_batches)
        if ep == 1 or ep % 5 == 0 or ep in save_set or ep == epochs:
            print(
                f"  ep {ep:2d}/{epochs} | tr_loss={tr_loss_sum/max(1,tr_batches):.4f} val_loss={va_loss_sum/vb:.4f} | "
                f"val acc: donus={100*va_t/vb:5.1f}% itki={100*va_th/vb:5.1f}% ates={100*va_f/vb:5.1f}% (recall={100*va_fr/vb:5.1f}%) | {time.time()-t0:.1f}s",
                flush=True,
            )

        if ep in save_set:
            ckpt = Path(f"{out_path.with_suffix('')}_ep{ep}.zip")
            model.save(str(ckpt))
            print(f"    -> ara kayit: {ckpt}", flush=True)

    model.save(str(out_path))
    out_path.with_suffix(".bc_meta.json").write_text(
        json.dumps(
            {
                "arch": "mlp",
                "data": str(data_path),
                "epochs": epochs,
                "save_epochs": list(save_epochs),
                "fire_pos_weight": fire_pos_weight,
                "transitions": int(n),
                "val_turn_acc": round(va_t / vb, 4),
                "val_throttle_acc": round(va_th / vb, 4),
                "val_fire_acc": round(va_f / vb, 4),
                "val_fire_recall": round(va_fr / vb, 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  Final model: {out_path}\n", flush=True)
    return out_path


def _parse_save_epochs(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def main():
    parser = argparse.ArgumentParser(description="Moduler BC (Behavior Cloning) egiticisi (v5 MLP ve v6 GRU).")
    parser.add_argument("--config", type=Path, default=None, help="Yapilandirma YAML dosyasi (orn. ajanlar/ajan_v6/v6.0/config.yaml).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path, help="Tek .npz veri dosyasi.")
    group.add_argument("--all-iosm-dir", type=Path, help="iosm_<pilot>.npz dosyalarinin bulundugu klasor.")
    parser.add_argument("--out", type=Path, default=None, help="Tek model cikti .zip yolu.")
    parser.add_argument("--out-dir", type=Path, default=None, help="--all-iosm-dir icin cikti klasoru.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--save-epochs", type=str, default="", help="Ara checkpoint epoch'lari (orn. '3,10,25').")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fire-pos-weight", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_agent_config(args.config) if args.config else None
    save_epochs = _parse_save_epochs(args.save_epochs)
    default_iosm_dir = cfg.iosm_klasoru if cfg else Path("ajanlar/ajan_v5/models/iosm")
    default_bc_out = (cfg.baslangic_bc_modeli if (cfg and cfg.baslangic_bc_modeli) else Path("ajanlar/ajan_v5/models/bc_init.zip"))

    if args.all_iosm_dir is not None:
        out_dir = args.out_dir or default_iosm_dir
        for idx, preset in enumerate(CPP_PRESETS):
            dp = args.all_iosm_dir / f"iosm_{preset}.npz"
            if not dp.is_file():
                print(f"  [ATLA] Veri yok: {dp}")
                continue
            train_bc_model(
                dp, out_dir / f"iosm_{preset}.zip", epochs=args.epochs, save_epochs=save_epochs,
                batch_size=args.batch_size, lr=args.lr, fire_pos_weight=args.fire_pos_weight,
                device=args.device, seed=args.seed + idx, cfg=cfg,
            )
    else:
        train_bc_model(
            args.data, args.out or default_bc_out, epochs=args.epochs, save_epochs=save_epochs,
            batch_size=args.batch_size, lr=args.lr, fire_pos_weight=args.fire_pos_weight,
            device=args.device, seed=args.seed, cfg=cfg,
        )


if __name__ == "__main__":
    main()
