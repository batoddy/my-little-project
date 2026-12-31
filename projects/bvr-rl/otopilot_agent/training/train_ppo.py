r"""ajan_v5 (MLP) ve ajan_v6 (GRU + Asimetrik Kritik) Asama 2 (Kritik On-Isitma) + Asama 3 (PPO) Egitim Giris Noktasi.

Kullanim (workspace-sade klasorunden):
  # 1) Yeni tek-satir YAML yontemi (v6.0):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_ppo.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml

  # 2) Klasik CLI yontemi (v5.3 devam komutu ile %100 uyumlu):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\train_ppo.py `
      --bc-model ajanlar\ajan_v5\models\bc_init.zip --iosm-dir ajanlar\ajan_v5\models\iosm --run-dir ajanlar\ajan_v5\v5.3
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

from otopilot_agent.env.combat_env import V5CombatEnv
from otopilot_agent.env.config import AgentConfig, load_agent_config
from otopilot_agent.training.callbacks import TeeStream, V5MonitorCallback
from otopilot_agent.training.kl_ppo import KLAnchoredPPO, set_actor_trainable
from otopilot_agent.training.policy import MaskedActorCriticPolicy
from otopilot_agent.training.policy_gru import RecurrentAsymmetricPolicy
from otopilot_agent.training.recurrent_ppo import RecurrentKLAsymmetricPPO

__all__ = ["KLAnchoredPPO", "RecurrentKLAsymmetricPPO", "V5MonitorCallback", "set_actor_trainable", "main"]


def _make_env_fn(iosm_dir, sp_dir, pfsp_file, seed, cfg: AgentConfig | None):
    def _init():
        torch.set_num_threads(1)
        return V5CombatEnv(iosm_dir=iosm_dir, self_play_dir=sp_dir, pfsp_stats_file=pfsp_file, seed=seed, config=cfg)
    return _init


def _parse_args():
    parser = argparse.ArgumentParser(description="Asama 2 (Kritik Isitma) + Asama 3 (2D PPO) egiticisi (v5 MLP & v6 GRU).")
    parser.add_argument("--config", type=Path, default=None, help="Yapilandirma YAML dosyasi (orn. ajanlar/ajan_v6/v6.0/config.yaml).")
    parser.add_argument("--bc-model", type=Path, default=None, help="Baslangic modeli (bc_init.zip veya checkpoint).")
    parser.add_argument("--kl-ref-model", type=Path, default=None, help="KL-capasi referans modeli (bos ise --bc-model kullanilir).")
    parser.add_argument("--iosm-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--kl-beta", type=float, default=None)
    parser.add_argument("--kl-beta-min", type=float, default=None)
    parser.add_argument("--kl-decay-steps", type=int, default=None)
    parser.add_argument("--sp-min-survive", type=float, default=None)
    parser.add_argument("--sp-min-reward", type=float, default=None)
    parser.add_argument("--mini-eval-interval", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-workers", type=int, default=None)
    parser.add_argument("--record-eval", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def _resolve_config(args) -> AgentConfig:
    cfg = load_agent_config(args.config) if args.config is not None else AgentConfig()
    if args.bc_model is not None:
        cfg.baslangic_bc_modeli = args.bc_model
    if args.kl_ref_model is not None:
        cfg.kl_referans_modeli = args.kl_ref_model
    if args.iosm_dir is not None:
        cfg.iosm_klasoru = args.iosm_dir
    if args.run_dir is not None:
        cfg.kosu_klasoru = args.run_dir
    if args.n_envs is not None:
        cfg.egitim.paralel_ortam_sayisi = args.n_envs
    if args.warmup_steps is not None:
        cfg.egitim.kritik_on_isitma_adimi = args.warmup_steps
    if args.total_steps is not None:
        cfg.egitim.toplam_ppo_adimi = args.total_steps
    if args.lr is not None:
        cfg.egitim.ogrenme_hizi = args.lr
    if args.ent_coef is not None:
        cfg.egitim.kesif_entropi_katsayisi = args.ent_coef
    if args.kl_beta is not None:
        cfg.egitim.kl_capasi_baslangic = args.kl_beta
    if args.kl_beta_min is not None:
        cfg.egitim.kl_capasi_taban = args.kl_beta_min
    if args.kl_decay_steps is not None:
        cfg.egitim.kl_sonumleme_adimi = args.kl_decay_steps
    if args.sp_min_survive is not None:
        cfg.rakipler.self_play_hayatta_kalma_esigi_yuzde = args.sp_min_survive
    if args.sp_min_reward is not None:
        cfg.rakipler.self_play_odul_esigi = args.sp_min_reward
    if args.mini_eval_interval is not None:
        cfg.egitim.mini_sinav_araligi = args.mini_eval_interval
    if args.eval_interval is not None:
        cfg.egitim.tam_sinav_araligi = args.eval_interval
    if args.eval_workers is not None:
        cfg.egitim.sinav_isci_sayisi = args.eval_workers
    if args.record_eval is not None:
        cfg.egitim.sinavda_kayit_al = args.record_eval
    if args.seed is not None:
        cfg.egitim.rastgelelik_tohumu = args.seed
    if cfg.baslangic_bc_modeli is None:
        raise SystemExit("HATA: --config icinde baslangic_bc_modeli veya CLI'da --bc-model belirtilmelidir.")
    return cfg


def main():
    args = _parse_args()
    cfg = _resolve_config(args)
    run_dir = cfg.kosu_klasoru
    is_gru = cfg.ag_mimarisi.mimari_tipi == "gru"

    if run_dir.exists() and any(p.name not in ("config.yaml", "ingredients.md") for p in run_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"HATA: Bu isimde bir kosu klasoru zaten veri iceriyor: {run_dir}\n"
            f"  Farkli bir kosu klasoru verin veya devam etmek icin --overwrite ekleyin."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = (run_dir / "konsol.txt").open("a", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = TeeStream(orig_stdout, log_fh)
    sys.stderr = TeeStream(orig_stderr, log_fh)
    try:
        eg = cfg.egitim
        print(f"\n{'='*78}", flush=True)
        print(f"Baslangic : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print(f"Ajan      : {cfg.ajan_adi} | mimari={cfg.ag_mimarisi.mimari_tipi} | sensors={cfg.ortam.gercekci_sensorler} | asym={cfg.ag_mimarisi.asimetrik_kritik}", flush=True)
        print(f"Komut     : {' '.join(sys.argv)}", flush=True)
        print(f"Ayarlar   : run_dir={run_dir} | bc={cfg.baslangic_bc_modeli} | n_envs={eg.paralel_ortam_sayisi} | "
              f"lr={eg.ogrenme_hizi} | ent={eg.kesif_entropi_katsayisi} | warmup={eg.kritik_on_isitma_adimi:,} | total={eg.toplam_ppo_adimi:,} | "
              f"kl={eg.kl_capasi_baslangic}->{eg.kl_capasi_taban} ({eg.kl_sonumleme_adimi:,}) | "
              f"sp_gate=(hay>={cfg.rakipler.self_play_hayatta_kalma_esigi_yuzde}%, odul>={cfg.rakipler.self_play_odul_esigi:+.2f})", flush=True)
        print(f"{'='*78}\n", flush=True)

        sp_dir = run_dir / "self_play_pool"
        sp_dir.mkdir(parents=True, exist_ok=True)
        pfsp_file = run_dir / "pfsp_stats.json"

        env_cfg = cfg if args.config is not None else None
        vec_env = SubprocVecEnv([
            _make_env_fn(cfg.iosm_klasoru, sp_dir, pfsp_file, eg.rastgelelik_tohumu + i * 101, env_cfg)
            for i in range(eg.paralel_ortam_sayisi)
        ])

        bc_loaded = PPO.load(str(cfg.baslangic_bc_modeli), device=args.device)
        kl_ref_path = cfg.kl_referans_modeli if cfg.kl_referans_modeli is not None else cfg.baslangic_bc_modeli
        kl_ref_loaded = bc_loaded if kl_ref_path == cfg.baslangic_bc_modeli else PPO.load(str(kl_ref_path), device=args.device)
        bc_ref_policy = copy.deepcopy(kl_ref_loaded.policy)
        bc_ref_policy.eval()
        for p in bc_ref_policy.parameters():
            p.requires_grad = False

        if is_gru:
            model = RecurrentKLAsymmetricPPO(
                RecurrentAsymmetricPolicy,
                vec_env,
                bc_policy=bc_ref_policy,
                kl_beta_start=eg.kl_capasi_baslangic,
                kl_beta_min=eg.kl_capasi_taban,
                kl_decay_steps=eg.kl_sonumleme_adimi,
                seq_len=cfg.ag_mimarisi.gru_sekans_uzunlugu_adim,
                learning_rate=eg.ogrenme_hizi,
                n_steps=eg.rollout_adimi,
                batch_size=eg.mini_yigin_boyutu,
                n_epochs=eg.epoch_sayisi,
                gamma=eg.indirim_faktoru_gamma,
                gae_lambda=eg.gae_lambda,
                clip_range=eg.ppo_kirpma_araligi,
                ent_coef=eg.kesif_entropi_katsayisi,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs=dict(
                    gru_hidden_size=cfg.ag_mimarisi.gru_gizli_boyut,
                    pi_net=cfg.ag_mimarisi.aktor_katmanlari,
                    vf_net=cfg.ag_mimarisi.kritik_katmanlari,
                    asymmetric_critic=cfg.ag_mimarisi.asimetrik_kritik,
                ),
                seed=eg.rastgelelik_tohumu,
                device=args.device,
            )
            model.policy.load_state_dict(bc_loaded.policy.state_dict())
            freeze_fn = lambda flag: model.policy.set_actor_trainable(flag)
            model_prefix = "ajan_v6"
        else:
            model = KLAnchoredPPO(
                MaskedActorCriticPolicy,
                vec_env,
                bc_policy=bc_ref_policy,
                kl_beta_start=eg.kl_capasi_baslangic,
                kl_beta_min=eg.kl_capasi_taban,
                kl_decay_steps=eg.kl_sonumleme_adimi,
                learning_rate=eg.ogrenme_hizi,
                n_steps=eg.rollout_adimi,
                batch_size=eg.mini_yigin_boyutu,
                n_epochs=eg.epoch_sayisi,
                gamma=eg.indirim_faktoru_gamma,
                gae_lambda=eg.gae_lambda,
                clip_range=eg.ppo_kirpma_araligi,
                ent_coef=eg.kesif_entropi_katsayisi,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs=dict(
                    net_arch=dict(pi=list(cfg.ag_mimarisi.aktor_katmanlari), vf=list(cfg.ag_mimarisi.kritik_katmanlari)),
                    activation_fn=torch.nn.SiLU,
                    share_features_extractor=False,
                ),
                seed=eg.rastgelelik_tohumu,
                device=args.device,
            )
            model.policy.load_state_dict(bc_loaded.policy.state_dict())
            freeze_fn = lambda flag: set_actor_trainable(model.policy, flag)
            model_prefix = "ajan_v5"

        model.policy.throttle_entropy_scale = 0.15
        model.policy.fire_entropy_scale = 0.05

        if eg.kritik_on_isitma_adimi > 0:
            print(f"=== ASAMA 2: Kritik On-Isitma ({eg.kritik_on_isitma_adimi:,} karar, aktor donuk) ===", flush=True)
            freeze_fn(False)
            cb_warm = V5MonitorCallback(
                run_dir=run_dir, self_play_dir=sp_dir, iosm_dir=cfg.iosm_klasoru,
                pfsp_stats_file=pfsp_file, mini_eval_interval=0, eval_interval=0,
                phase_label="A2-WARM", config=env_cfg, model_prefix=model_prefix,
            )
            model.learn(total_timesteps=eg.kritik_on_isitma_adimi, callback=cb_warm, reset_num_timesteps=True)
            freeze_fn(True)
            model.save(str(run_dir / "after_warmup.zip"))

        if eg.toplam_ppo_adimi > 0:
            print(
                f"\n=== ASAMA 3: 2D PPO ({eg.toplam_ppo_adimi:,} karar, lr={eg.ogrenme_hizi}, ent={eg.kesif_entropi_katsayisi}, "
                f"KL {eg.kl_capasi_baslangic} -> {eg.kl_capasi_taban} ilk {eg.kl_sonumleme_adimi:,}) ===",
                flush=True,
            )
            cb_main = V5MonitorCallback(
                run_dir=run_dir, self_play_dir=sp_dir, iosm_dir=cfg.iosm_klasoru,
                pfsp_stats_file=pfsp_file,
                sp_min_survive=cfg.rakipler.self_play_hayatta_kalma_esigi_yuzde,
                sp_min_reward=cfg.rakipler.self_play_odul_esigi,
                mini_eval_interval=eg.mini_sinav_araligi, eval_interval=eg.tam_sinav_araligi,
                eval_workers=eg.sinav_isci_sayisi, record_eval=eg.sinavda_kayit_al,
                bc_ref_path=kl_ref_path, phase_label="A3-PPO",
                config=env_cfg, model_prefix=model_prefix,
            )
            model.learn(total_timesteps=eg.toplam_ppo_adimi, callback=cb_main, reset_num_timesteps=True)
            final_path = run_dir / f"{model_prefix}_final.zip"
            model.save(str(final_path))
            print(f"\nEgitim tamamlandi: {final_path}", flush=True)
        vec_env.close()
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fh.close()


if __name__ == "__main__":
    main()
