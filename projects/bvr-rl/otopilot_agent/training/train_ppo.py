r"""ajan_v5 Asama 2 (Kritik On-Isitma) + Asama 3 (KL-Capali PFSP + IOSM + 6 C++ 2D PPO) Egitim Giris Noktasi.

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_ppo.py `
      --bc-model ajanlar\ajan_v5\models\bc_init.zip `
      --iosm-dir ajanlar\ajan_v5\models\iosm `
      --run-dir ajanlar\ajan_v5\v5.3 `
      --n-envs 14 --warmup-steps 50000 --total-steps 2000000
"""
from __future__ import annotations

import argparse
import copy
import datetime
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from otopilot_agent.training.policy import MaskedActorCriticPolicy
from otopilot_agent.training.callbacks import TeeStream, V5MonitorCallback
from otopilot_agent.training.kl_ppo import KLAnchoredPPO, set_actor_trainable
from otopilot_agent.env.combat_env import V5CombatEnv

__all__ = ["KLAnchoredPPO", "V5MonitorCallback", "set_actor_trainable", "main"]


def _make_env_fn(iosm_dir, sp_dir, pfsp_file, seed):
    def _init():
        return V5CombatEnv(iosm_dir=iosm_dir, self_play_dir=sp_dir, pfsp_stats_file=pfsp_file, seed=seed)
    return _init


def _parse_args():
    parser = argparse.ArgumentParser(description="ajan_v5 Asama 2 (Kritik Isitma) + Asama 3 (2D PPO) egiticisi.")
    parser.add_argument("--bc-model", type=Path, required=True, help="Baslangic modeli (bc_init.zip veya after_warmup.zip).")
    parser.add_argument("--kl-ref-model", type=Path, default=None, help="KL-capasi referans modeli (bos ise --bc-model kullanilir).")
    parser.add_argument("--iosm-dir", type=Path, default=Path("ajanlar/ajan_v5/models/iosm"))
    parser.add_argument("--run-dir", type=Path, default=Path("ajanlar/ajan_v5/v5.3"))
    parser.add_argument("--n-envs", type=int, default=14)
    parser.add_argument("--warmup-steps", type=int, default=50_000)
    parser.add_argument("--total-steps", type=int, default=3_000_000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--kl-beta", type=float, default=0.06)
    parser.add_argument("--kl-beta-min", type=float, default=0.00)
    parser.add_argument("--kl-decay-steps", type=int, default=500_000)
    parser.add_argument("--sp-min-survive", type=float, default=65.0)
    parser.add_argument("--sp-min-reward", type=float, default=-0.60)
    parser.add_argument("--mini-eval-interval", type=int, default=50_000,
                        help="Mini C++ (12 mac) + ag rontgeni araligi (0=kapali, varsayilan: 50000).")
    parser.add_argument("--eval-interval", type=int, default=250_000)
    parser.add_argument("--eval-workers", type=int, default=12)
    parser.add_argument("--record-eval", action=argparse.BooleanOptionalAction, default=True,
                        help="Her checkpoint sinavinda 6 C++ rakibinden 2'ser BVR-Viewer kaydi al (varsayilan: acik).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Ayni isimde --run-dir zaten varsa hata vermek yerine uzerine yaz / devam et.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"HATA: Bu isimde bir kosu klasoru zaten var: {args.run_dir}\n"
            f"  Farkli bir --run-dir adi verin veya bilerek uzerine yazmak icin --overwrite ekleyin."
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = (args.run_dir / "konsol.txt").open("a", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = TeeStream(orig_stdout, log_fh)
    sys.stderr = TeeStream(orig_stderr, log_fh)
    try:
        print(f"\n{'='*78}", flush=True)
        print(f"Baslangic : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print(f"Komut     : {' '.join(sys.argv)}", flush=True)
        print(f"Ayarlar   : run_dir={args.run_dir} | bc={args.bc_model} | n_envs={args.n_envs} | "
              f"lr={args.lr} | ent={args.ent_coef} | warmup={args.warmup_steps:,} | total={args.total_steps:,} | "
              f"kl={args.kl_beta}->{args.kl_beta_min} ({args.kl_decay_steps:,}) | "
              f"sp_gate=(hay>={args.sp_min_survive}%, odul>={args.sp_min_reward:+.2f}) | record_eval={args.record_eval}", flush=True)
        print(f"{'='*78}\n", flush=True)

        sp_dir = args.run_dir / "self_play_pool"
        sp_dir.mkdir(parents=True, exist_ok=True)
        pfsp_file = args.run_dir / "pfsp_stats.json"

        vec_env = SubprocVecEnv([
            _make_env_fn(args.iosm_dir, sp_dir, pfsp_file, args.seed + i * 101)
            for i in range(args.n_envs)
        ])

        bc_loaded = PPO.load(str(args.bc_model), device=args.device)
        kl_ref_path = args.kl_ref_model if args.kl_ref_model is not None else args.bc_model
        kl_ref_loaded = bc_loaded if kl_ref_path == args.bc_model else PPO.load(str(kl_ref_path), device=args.device)
        bc_ref_policy = copy.deepcopy(kl_ref_loaded.policy)
        bc_ref_policy.eval()
        for p in bc_ref_policy.parameters():
            p.requires_grad = False

        model = KLAnchoredPPO(
            MaskedActorCriticPolicy,
            vec_env,
            bc_policy=bc_ref_policy,
            kl_beta_start=args.kl_beta,
            kl_beta_min=args.kl_beta_min,
            kl_decay_steps=args.kl_decay_steps,
            learning_rate=args.lr,
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.SiLU, share_features_extractor=False),
            seed=args.seed,
            device=args.device,
        )
        model.policy.load_state_dict(bc_loaded.policy.state_dict())
        model.policy.throttle_entropy_scale = 0.15
        model.policy.fire_entropy_scale = 0.05

        if args.warmup_steps > 0:
            print(f"=== ASAMA 2: Kritik On-Isitma ({args.warmup_steps:,} karar, aktor donuk) ===", flush=True)
            set_actor_trainable(model.policy, False)
            cb_warm = V5MonitorCallback(
                run_dir=args.run_dir, self_play_dir=sp_dir, iosm_dir=args.iosm_dir,
                pfsp_stats_file=pfsp_file, mini_eval_interval=0, eval_interval=0, phase_label="A2-WARM",
            )
            model.learn(total_timesteps=args.warmup_steps, callback=cb_warm, reset_num_timesteps=True)
            set_actor_trainable(model.policy, True)
            model.save(str(args.run_dir / "after_warmup.zip"))

        if args.total_steps > 0:
            print(
                f"\n=== ASAMA 3: 2D PPO ({args.total_steps:,} karar, lr={args.lr}, ent={args.ent_coef}, "
                f"KL {args.kl_beta} -> {args.kl_beta_min} ilk {args.kl_decay_steps:,}) ===",
                flush=True,
            )
            cb_main = V5MonitorCallback(
                run_dir=args.run_dir, self_play_dir=sp_dir, iosm_dir=args.iosm_dir,
                pfsp_stats_file=pfsp_file,
                sp_min_survive=args.sp_min_survive, sp_min_reward=args.sp_min_reward,
                mini_eval_interval=args.mini_eval_interval, eval_interval=args.eval_interval,
                eval_workers=args.eval_workers, record_eval=args.record_eval,
                bc_ref_path=kl_ref_path, phase_label="A3-PPO",
            )
            model.learn(total_timesteps=args.total_steps, callback=cb_main, reset_num_timesteps=True)
            final_path = args.run_dir / "ajan_v5_final.zip"
            model.save(str(final_path))
            print(f"\nEgitim tamamlandi: {final_path}", flush=True)
        vec_env.close()
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fh.close()


if __name__ == "__main__":
    main()
