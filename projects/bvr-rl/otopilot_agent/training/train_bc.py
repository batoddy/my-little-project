r"""Moduler BC (Behavior Cloning) egiticisi: .npz veri setinden SB3 PPO (.zip) formatinda
MaskedActorCriticPolicy + MissileAttentionExtractor modelleri uretir.

Ornek kullanim (workspace-sade klasorunden):
  # Ana ajan BC on-egitimi:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
      --data ajanlar\ajan_v5\bc_data\main_standart_skate.npz `
      --out ajanlar\ajan_v5\models\bc_init.zip --epochs 30

  # Tek bir IOSM rakibi (3 zorluk kopyasi: ep3, ep10, ep25):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
      --data ajanlar\ajan_v5\bc_data\iosm_banzai.npz `
      --out ajanlar\ajan_v5\models\iosm\iosm_banzai.zip --epochs 25 --save-epochs 3,10,25

  # 6 IOSM veri setinin tamamini tek seferde egit:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_bc.py `
      --all-iosm-dir ajanlar\ajan_v5\bc_data --out-dir ajanlar\ajan_v5\models\iosm --epochs 25 --save-epochs 3,10,25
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
from otopilot_agent.env.observation import observation_size
from otopilot_agent.training.policy import MaskedActorCriticPolicy
from otopilot_agent.env.scenarios import CPP_PRESETS


class _StubV5Env(gym.Env):
    """SB3 PPO nesnesini dogru uzaylarla (129 -> [9, 3, 2]) kurmak icin hafif ortam."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(observation_size(ACTION_COUNT, THROTTLE_COUNT),), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

    def reset(self, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}


def build_v5_ppo_model(device: str = "auto", seed: int = 0) -> PPO:
    """ingredients.md'de kilitlenen ajan_v5.0 mimarisiyle taze PPO nesnesi olusturur."""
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


def _split_heads(policy: MaskedActorCriticPolicy, obs_batch: torch.Tensor):
    dist = policy.get_distribution(obs_batch)
    maneuver_dist, throttle_dist, fire_dist = dist.distribution
    return maneuver_dist.logits, throttle_dist.logits, fire_dist.logits


def _bc_loss_and_metrics(
    policy: MaskedActorCriticPolicy,
    obs_b: torch.Tensor,
    act_b: torch.Tensor,
    cf_b: torch.Tensor,
    fire_pos_weight: float,
):
    turn_logits, thr_logits, fire_logits = _split_heads(policy, obs_b)
    loss_turn = F.cross_entropy(turn_logits, act_b[:, 0])
    loss_thr = F.cross_entropy(thr_logits, act_b[:, 1])

    unlocked = cf_b.bool()
    if unlocked.any():
        weights = torch.tensor([1.0, fire_pos_weight], device=obs_b.device, dtype=fire_logits.dtype)
        loss_fire = F.cross_entropy(fire_logits[unlocked], act_b[unlocked, 2], weight=weights)
    else:
        loss_fire = torch.zeros((), device=obs_b.device)

    total_loss = loss_turn + 0.35 * loss_thr + 0.50 * loss_fire

    with torch.no_grad():
        turn_acc = (turn_logits.argmax(dim=1) == act_b[:, 0]).float().mean().item()
        thr_acc = (thr_logits.argmax(dim=1) == act_b[:, 1]).float().mean().item()
        if unlocked.any():
            f_pred = fire_logits[unlocked].argmax(dim=1)
            f_true = act_b[unlocked, 2]
            fire_acc = (f_pred == f_true).float().mean().item()
            pos_mask = f_true == 1
            fire_rec = (f_pred[pos_mask] == 1).float().mean().item() if pos_mask.any() else 1.0
        else:
            fire_acc, fire_rec = 1.0, 1.0

    return total_loss, turn_acc, thr_acc, fire_acc, fire_rec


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
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    loaded = np.load(data_path, allow_pickle=False)
    obs = loaded["obs"].astype(np.float32)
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

    # Yalniz aktör tarafini (pi_features_extractor + mlp_extractor.policy_net + action_net) egit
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
            optimizer.zero_grad()
            loss, _, _, _, _ = _bc_loss_and_metrics(policy, ob, ac, cf, fire_pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            optimizer.step()
            tr_loss_sum += loss.item()
            tr_batches += 1
        scheduler.step()

        policy.eval()
        va_loss_sum, va_t, va_th, va_f, va_fr, va_batches = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for ob, ac, cf in va_loader:
                ob, ac, cf = ob.to(dev), ac.to(dev), cf.to(dev)
                loss, ta, tha, fa, fr = _bc_loss_and_metrics(policy, ob, ac, cf, fire_pos_weight)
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
            stem = out_path.with_suffix("")
            ckpt = Path(f"{stem}_ep{ep}.zip")
            model.save(str(ckpt))
            print(f"    -> ara kayit: {ckpt}", flush=True)

    model.save(str(out_path))
    meta_out = out_path.with_suffix(".bc_meta.json")
    meta_out.write_text(
        json.dumps(
            {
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
    parser = argparse.ArgumentParser(description="ajan_v5.0 moduler BC (Behavior Cloning) egiticisi.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path, help="Tek .npz veri dosyasi.")
    group.add_argument("--all-iosm-dir", type=Path, help="iosm_<pilot>.npz dosyalarinin bulundugu klasor.")
    parser.add_argument("--out", type=Path, default=None, help="Tek model cikti .zip yolu.")
    parser.add_argument("--out-dir", type=Path, default=Path("ajanlar/ajan_v5/models/iosm"), help="--all-iosm-dir icin cikti klasoru.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--save-epochs", type=str, default="", help="Ara checkpoint epoch'lari (orn. '3,10,25').")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fire-pos-weight", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    save_epochs = _parse_save_epochs(args.save_epochs)
    if args.all_iosm_dir is not None:
        for idx, preset in enumerate(CPP_PRESETS):
            dp = args.all_iosm_dir / f"iosm_{preset}.npz"
            if not dp.is_file():
                print(f"  [ATLA] Veri yok: {dp}")
                continue
            out_zip = args.out_dir / f"iosm_{preset}.zip"
            train_bc_model(
                dp, out_zip, epochs=args.epochs, save_epochs=save_epochs,
                batch_size=args.batch_size, lr=args.lr, fire_pos_weight=args.fire_pos_weight,
                device=args.device, seed=args.seed + idx,
            )
    else:
        out_zip = args.out or Path("ajanlar/ajan_v5/models/bc_init.zip")
        train_bc_model(
            args.data, out_zip, epochs=args.epochs, save_epochs=save_epochs,
            batch_size=args.batch_size, lr=args.lr, fire_pos_weight=args.fire_pos_weight,
            device=args.device, seed=args.seed,
        )


if __name__ == "__main__":
    main()
