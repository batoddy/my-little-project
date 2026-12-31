r"""ajan_v5.0 Asama 2 (Kritik On-Isitma) + Asama 3 (KL-Capali PFSP + IOSM + 6 C++ 2D PPO) Egiticisi.

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\train_v5.py `
      --bc-model ajanlar\ajan_v5\models\bc_init.zip `
      --iosm-dir ajanlar\ajan_v5\models\iosm `
      --run-dir ajanlar\ajan_v5\runs\v5_0 `
      --n-envs 14 --warmup-steps 50000 --total-steps 3000000
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from otopilot_agent.training.policy import MaskedActorCriticPolicy
from otopilot_agent.v5.eval_v5 import RECORD_GEOM_INDICES, _run_eval_match, evaluate_mini, evaluate_model, format_report
from otopilot_agent.v5.report_v5 import generate_v5_report
from otopilot_agent.v5.scenarios import EXAM_GEOMETRIES_10
from otopilot_agent.v5.v5_env import V5CombatEnv
from simulator.scenario import RECORDINGS_DIRECTORY


class KLAnchoredPPO(PPO):
    """Ilk kl_decay_steps boyunca BC politikasina sonumlenen KL cezasi (beta: kl_beta_start -> kl_beta_min) ekleyen PPO."""

    def __init__(
        self,
        *args,
        bc_policy=None,
        kl_beta_start: float = 0.06,
        kl_beta_min: float = 0.00,
        kl_decay_steps: int = 500_000,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.bc_policy = bc_policy
        self.kl_beta_start = float(kl_beta_start)
        self.kl_beta_min = float(kl_beta_min)
        self.kl_decay_steps = max(1, int(kl_decay_steps))
        self.current_kl_beta = float(kl_beta_start) if bc_policy is not None else 0.0
        self.last_kl_value = 0.0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0
        self.last_clip_fraction = 0.0
        self.last_approx_kl = 0.0
        self.last_explained_variance = 0.0

    def _kl_to_bc(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        if self.bc_policy is None or self.current_kl_beta <= 0.0:
            return torch.zeros((), device=obs_tensor.device)
        cur_dist = self.policy.get_distribution(obs_tensor)
        with torch.no_grad():
            ref_dist = self.bc_policy.get_distribution(obs_tensor)
        kl_heads = [
            torch.distributions.kl_divergence(c, r)
            for c, r in zip(cur_dist.distribution, ref_dist.distribution)
        ]
        # Manevra + 0.15*itki + 0.05*ates KL (maskeli ates kilitliyken 0)
        kl = kl_heads[0] + 0.15 * kl_heads[1] + 0.05 * kl_heads[2]
        return kl.mean()

    def train(self) -> None:
        if self.bc_policy is not None:
            frac = max(0.0, 1.0 - self.num_timesteps / self.kl_decay_steps)
            self.current_kl_beta = self.kl_beta_min + (self.kl_beta_start - self.kl_beta_min) * frac
        else:
            self.current_kl_beta = 0.0

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)

        kl_vals, pg_vals, vf_vals, clip_vals, akl_vals = [], [], [], [], []
        for _ in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions.long()
                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                log_ratio = log_prob - rollout_data.old_log_prob
                ratio = torch.exp(log_ratio)
                policy_loss = -torch.min(
                    advantages * ratio,
                    advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range),
                ).mean()
                value_loss = F.mse_loss(rollout_data.returns, values)
                entropy_loss = -torch.mean(entropy)

                kl_term = self._kl_to_bc(rollout_data.observations)
                kl_vals.append(float(kl_term.detach().cpu().item()))
                pg_vals.append(float(policy_loss.detach().cpu().item()))
                vf_vals.append(float(value_loss.detach().cpu().item()))
                with torch.no_grad():
                    clip_vals.append(float(((ratio - 1.0).abs() > clip_range).float().mean().item()))
                    akl_vals.append(float(((ratio - 1.0) - log_ratio).mean().item()))
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.current_kl_beta * kl_term

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

        self._n_updates += self.n_epochs
        self.last_kl_value = float(np.mean(kl_vals)) if kl_vals else 0.0
        self.last_policy_loss = float(np.mean(pg_vals)) if pg_vals else 0.0
        self.last_value_loss = float(np.mean(vf_vals)) if vf_vals else 0.0
        self.last_clip_fraction = float(np.mean(clip_vals)) if clip_vals else 0.0
        self.last_approx_kl = float(np.mean(akl_vals)) if akl_vals else 0.0
        # Explained variance: kritik agi gercek getirinin ne kadarini acikliyor (1.0=mukemmel, <=0=kor)
        y_pred = self.rollout_buffer.values.flatten()
        y_true = self.rollout_buffer.returns.flatten()
        var_y = float(np.var(y_true))
        self.last_explained_variance = float(1.0 - np.var(y_true - y_pred) / var_y) if var_y > 1e-8 else 0.0


class _TeeStream:
    """Terminal ciktisini hem ekrana hem konsol.txt dosyasina anlik yazar."""

    def __init__(self, primary, log_file):
        self.primary = primary
        self.log_file = log_file

    def write(self, data):
        self.primary.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self):
        self.primary.flush()
        self.log_file.flush()

    def isatty(self):
        return False


def set_actor_trainable(policy: MaskedActorCriticPolicy, trainable: bool) -> None:
    for mod in (policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net):
        for p in mod.parameters():
            p.requires_grad = trainable


class V5MonitorCallback(BaseCallback):
    """Her rollout'ta terminale canli ozet basar, PFSP istatistigini gunceller,
    100k'da self-play havuzuna ekler, 250k'da 60+30 maclik standart karne kosar."""

    def __init__(
        self,
        *,
        run_dir: Path,
        self_play_dir: Path,
        iosm_dir: Path | None,
        pfsp_stats_file: Path,
        sp_interval: int = 0,
        sp_min_survive: float = 65.0,
        sp_min_reward: float = -0.60,
        mini_eval_interval: int = 50_000,
        eval_interval: int = 250_000,
        eval_workers: int = 12,
        record_eval: bool = True,
        bc_ref_path: Path | None = None,
        phase_label: str = "A3-PPO",
    ):
        super().__init__()
        self.run_dir = run_dir
        self.self_play_dir = self_play_dir
        self.iosm_dir = iosm_dir
        self.pfsp_stats_file = pfsp_stats_file
        self.sp_interval = sp_interval
        self.sp_min_survive = sp_min_survive
        self.sp_min_reward = sp_min_reward
        self.mini_eval_interval = mini_eval_interval
        self.eval_interval = eval_interval
        self.eval_workers = eval_workers
        self.record_eval = record_eval
        self.bc_ref_path = bc_ref_path
        self.phase_label = phase_label

        self.window = collections.deque(maxlen=160)
        self.total_episodes = 0
        self.opp_ema: dict[str, float] = {}
        self.history: list[dict] = []
        self.next_sp_step = sp_interval
        self.next_mini_step = mini_eval_interval
        self.next_eval_step = eval_interval
        self.t0 = time.time()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep = info.get("v5_episode")
            if ep is None:
                continue
            self.window.append(ep)
            self.total_episodes += 1
            tag = ep["enemy"]
            won = 1.0 if ep["outcome"] == "win" else (0.5 if ep["outcome"] == "draw" else 0.0)
            self.opp_ema[tag] = 0.85 * self.opp_ema.get(tag, 0.5) + 0.15 * won
        return True

    def _on_rollout_end(self) -> None:
        if not self.window:
            return
        self.pfsp_stats_file.write_text(json.dumps(self.opp_ema, indent=2), encoding="utf-8")

        n = len(self.window)
        win_pct = 100.0 * sum(e["outcome"] == "win" for e in self.window) / n
        surv_pct = 100.0 * sum(e["outcome"] in ("win", "draw") for e in self.window) / n
        draw_pct = 100.0 * sum(e["outcome"] == "draw" for e in self.window) / n
        avg_shots = sum(e["shots"] for e in self.window) / n
        avg_rew = sum(e["total_reward"] for e in self.window) / n
        straight_pct = sum(e["straight_pct"] for e in self.window) / n
        elapsed = time.time() - self.t0
        sps = self.num_timesteps / max(1.0, elapsed)
        beta = getattr(self.model, "current_kl_beta", 0.0)

        print(
            f"[{self.num_timesteps:7d}] {self.phase_label} | son {n:3d} blm (top {self.total_episodes:5d}): "
            f"dus %{win_pct:4.1f} hay %{surv_pct:5.1f} ber %{draw_pct:4.1f} | "
            f"odul {avg_rew:+5.2f} atis {avg_shots:3.1f} duz %{straight_pct:4.1f} | "
            f"KL={beta:.3f} | {sps:5.0f} kr/s | {elapsed/60:.1f} dk",
            flush=True,
        )

        loss_pct = 100.0 * sum(e["outcome"] == "loss" for e in self.window) / n
        trade_pct = 100.0 * sum(e["outcome"] == "trade" for e in self.window) / n
        avg_time_s = sum(e.get("time_s", 0.0) for e in self.window) / n
        kl_val = float(getattr(self.model, "last_kl_value", 0.0))

        row = {
            "steps": int(self.num_timesteps),
            "episodes": int(self.total_episodes),
            "win_pct": round(win_pct, 1),
            "survive_pct": round(surv_pct, 1),
            "loss_pct": round(loss_pct, 1),
            "trade_pct": round(trade_pct, 1),
            "draw_pct": round(draw_pct, 1),
            "avg_shots": round(avg_shots, 2),
            "avg_time_s": round(avg_time_s, 1),
            "avg_reward": round(avg_rew, 3),
            "straight_pct": round(straight_pct, 1),
            "kl_beta": round(float(beta), 4),
            "kl_value": round(kl_val, 4),
            "policy_loss": round(float(getattr(self.model, "last_policy_loss", 0.0)), 5),
            "value_loss": round(float(getattr(self.model, "last_value_loss", 0.0)), 5),
            "clip_fraction": round(float(getattr(self.model, "last_clip_fraction", 0.0)), 4),
            "approx_kl": round(float(getattr(self.model, "last_approx_kl", 0.0)), 5),
            "explained_variance": round(float(getattr(self.model, "last_explained_variance", 0.0)), 4),
        }
        self.history.append(row)
        with (self.run_dir / "egitim_gunlugu.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        generate_v5_report(self.run_dir)

        if self.sp_interval > 0 and self.num_timesteps >= self.next_sp_step:
            sp_path = self.self_play_dir / f"sp_{self.num_timesteps // 1000}k.zip"
            self.model.save(str(sp_path))
            print(f"  >> Self-Play havuzuna eklendi: {sp_path.name}", flush=True)
            self.next_sp_step += self.sp_interval

        ran_full_eval = False
        if self.eval_interval > 0 and self.num_timesteps >= self.next_eval_step:
            ran_full_eval = True
            step_k = self.num_timesteps // 1000
            ckpt = self.run_dir / "checkpoints" / f"ajan_v5_{step_k}k.zip"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(ckpt))
            rec_dir = (Path(RECORDINGS_DIRECTORY) / "ajan_v5" / self.run_dir.name / f"ppo_{step_k}k") if self.record_eval else None
            report = evaluate_model(ckpt, iosm_dir=self.iosm_dir, workers=self.eval_workers, record_dir=rec_dir, quiet=True)
            print(format_report(report), flush=True)
            if rec_dir:
                print(f"  >> BVR-Viewer sinav kayitlari: {rec_dir}", flush=True)
                self._record_self_play_samples(ckpt, rec_dir)
            (ckpt.with_suffix(".karne.json")).write_text(json.dumps(report, indent=2), encoding="utf-8")

            # Self-Play kalite kapisi: yalniz hayatta kalma ve odul esigini gecen modeller havuza girer
            cpp_tot = (report.get("cpp_60") or {}).get("total")
            if cpp_tot is not None:
                surv = float(cpp_tot["survive_pct"])
                rew = float(cpp_tot["avg_reward"])
                if surv >= self.sp_min_survive and rew >= self.sp_min_reward:
                    sp_path = self.self_play_dir / f"sp_{step_k}k.zip"
                    self.model.save(str(sp_path))
                    print(
                        f"  >> Self-Play kalite kapisi GECILDI (hay %{surv:.1f} >= %{self.sp_min_survive:.0f}, "
                        f"odul {rew:+.2f} >= {self.sp_min_reward:+.2f}) -> {sp_path.name}",
                        flush=True,
                    )
                else:
                    print(
                        f"  >> Self-Play kalite kapisi GECILEMEDI (hay %{surv:.1f}, odul {rew:+.2f}) — havuza eklenmedi",
                        flush=True,
                    )

            generate_v5_report(self.run_dir)
            self.next_eval_step += self.eval_interval

    def _record_self_play_samples(self, ckpt: Path, rec_dir: Path) -> None:
        """Self-Play havuzundaki en guncel rakibe (veya ilk checkpoint'te kendine) karsi 2 BVR-Viewer kaydi alir."""
        sp_models = sorted(self.self_play_dir.glob("sp_*.zip"), key=lambda p: p.stat().st_mtime)
        opp_zip = sp_models[-1] if sp_models else ckpt
        opp_label = opp_zip.stem if sp_models else "mirror"
        for gi in RECORD_GEOM_INDICES:
            try:
                _run_eval_match(
                    (str(ckpt), "selfplay", str(opp_zip), f"selfplay_{opp_label}", EXAM_GEOMETRIES_10[gi], 900 + gi, str(rec_dir), True)
                )
            except Exception as exc:
                print(f"  >> Self-Play kayit uyarisi ({opp_label}, geom={gi}): {exc}", flush=True)

        if self.mini_eval_interval > 0 and self.num_timesteps >= self.next_mini_step:
            while self.next_mini_step <= self.num_timesteps:
                self.next_mini_step += self.mini_eval_interval
            if not ran_full_eval:
                tmp_zip = self.run_dir / "_mini_tmp.zip"
                self.model.save(str(tmp_zip))
                mini = evaluate_mini(tmp_zip, workers=self.eval_workers, bc_model_path=self.bc_ref_path or Path("ajanlar/ajan_v5/models/bc_init.zip"))
                tmp_zip.unlink(missing_ok=True)
                mini["steps"] = int(self.num_timesteps)
                with (self.run_dir / "mini_sinavlar.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(mini) + "\n")
                c12 = mini["cpp_12"]
                xr = mini.get("xray") or {}
                drift = xr.get("bc_drift") or {}
                print(
                    f"  >> [MINI-SINAV {self.num_timesteps//1000}k | 12 C++ ({mini['elapsed_s']:.0f}s)] "
                    f"dus %{c12['win_pct']:4.1f} olm %{c12['loss_pct']:4.1f} odul {c12['avg_reward']:+5.2f} "
                    f"| KL_donus={drift.get('kl_turn', 0):.3f} BC_fark=%{drift.get('diff_turn_no_threat_pct', 0):.1f}",
                    flush=True,
                )
                generate_v5_report(self.run_dir)


def _make_env_fn(iosm_dir, sp_dir, pfsp_file, seed):
    def _init():
        return V5CombatEnv(iosm_dir=iosm_dir, self_play_dir=sp_dir, pfsp_stats_file=pfsp_file, seed=seed)
    return _init


def main():
    parser = argparse.ArgumentParser(description="ajan_v5.0 Asama 2 (Kritik Isitma) + Asama 3 (2D PPO) egiticisi.")
    parser.add_argument("--bc-model", type=Path, required=True, help="Baslangic modeli (bc_init.zip veya after_warmup.zip).")
    parser.add_argument("--kl-ref-model", type=Path, default=None, help="KL-capasi referans modeli (bos ise --bc-model kullanilir).")
    parser.add_argument("--iosm-dir", type=Path, default=Path("ajanlar/ajan_v5/models/iosm"))
    parser.add_argument("--run-dir", type=Path, default=Path("ajanlar/ajan_v5/runs/v5_0"))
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
    args = parser.parse_args()

    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"HATA: Bu isimde bir kosu klasoru zaten var: {args.run_dir}\n"
            f"  Farkli bir --run-dir adi verin (or. v5_2) veya bilerek uzerine yazmak icin --overwrite ekleyin."
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    konsol_path = args.run_dir / "konsol.txt"
    log_fh = konsol_path.open("a", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_stdout, log_fh)
    sys.stderr = _TeeStream(orig_stderr, log_fh)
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

        # === ASAMA 2: KRITIK ON-ISITMA (Aktor donuk) ===
        if args.warmup_steps > 0:
            print(f"=== ASAMA 2: Kritik On-Isitma ({args.warmup_steps:,} karar, aktor donuk) ===", flush=True)
            set_actor_trainable(model.policy, False)
            cb_warm = V5MonitorCallback(
                run_dir=args.run_dir, self_play_dir=sp_dir, iosm_dir=args.iosm_dir,
                pfsp_stats_file=pfsp_file, sp_interval=0, mini_eval_interval=0, eval_interval=0, phase_label="A2-WARM",
            )
            model.learn(total_timesteps=args.warmup_steps, callback=cb_warm, reset_num_timesteps=True)
            set_actor_trainable(model.policy, True)
            model.save(str(args.run_dir / "after_warmup.zip"))

        # === ASAMA 3: 2D PPO + KL-CAPASI + PFSP/IOSM/6 C++ ===
        if args.total_steps > 0:
            print(
                f"\n=== ASAMA 3: 2D PPO ({args.total_steps:,} karar, lr={args.lr}, ent={args.ent_coef}, "
                f"KL {args.kl_beta} -> {args.kl_beta_min} ilk {args.kl_decay_steps:,}) ===",
                flush=True,
            )
            cb_main = V5MonitorCallback(
                run_dir=args.run_dir, self_play_dir=sp_dir, iosm_dir=args.iosm_dir,
                pfsp_stats_file=pfsp_file, sp_interval=0,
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
