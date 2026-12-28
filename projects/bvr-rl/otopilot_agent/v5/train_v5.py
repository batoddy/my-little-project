"""ajan_v5.0 Asama 2 (Kritik On-Isitma) + Asama 3 (KL-Capali PFSP + IOSM + 6 C++ 2D PPO) Egiticisi.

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
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from otopilot_agent.training.policy import MaskedActorCriticPolicy
from otopilot_agent.v5.eval_v5 import evaluate_model, format_report
from otopilot_agent.v5.v5_env import V5CombatEnv


class KLAnchoredPPO(PPO):
    """Ilk kl_decay_steps boyunca BC politikasina sonumlenen KL cezasi (beta: kl_beta_start -> 0) ekleyen PPO."""

    def __init__(self, *args, bc_policy=None, kl_beta_start: float = 0.02, kl_decay_steps: int = 300_000, **kwargs):
        super().__init__(*args, **kwargs)
        self.bc_policy = bc_policy
        self.kl_beta_start = float(kl_beta_start)
        self.kl_decay_steps = max(1, int(kl_decay_steps))
        self.current_kl_beta = float(kl_beta_start) if bc_policy is not None else 0.0
        self.last_kl_value = 0.0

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
            self.current_kl_beta = self.kl_beta_start * frac
        else:
            self.current_kl_beta = 0.0

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)

        kl_vals = []
        for _ in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions.long()
                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = -torch.min(
                    advantages * ratio,
                    advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range),
                ).mean()
                value_loss = F.mse_loss(rollout_data.returns, values)
                entropy_loss = -torch.mean(entropy)

                kl_term = self._kl_to_bc(rollout_data.observations)
                kl_vals.append(float(kl_term.detach().cpu().item()))
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.current_kl_beta * kl_term

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

        self._n_updates += self.n_epochs
        self.last_kl_value = float(np.mean(kl_vals)) if kl_vals else 0.0


def set_actor_trainable(policy: MaskedActorCriticPolicy, trainable: bool) -> None:
    for mod in (policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net):
        for p in mod.parameters():
            p.requires_grad = trainable


def _write_html_report(history: list[dict], out_path: Path) -> None:
    """Egitim ilerleyisini tek dosyada SVG grafiklerle gosteren hafif HTML rapor."""
    if not history:
        return

    def _svg_chart(title: str, series: list[tuple[str, str, list[float]]], ymin: float, ymax: float) -> str:
        w, h, pad = 540, 210, 38
        xs = [row["steps"] for row in history]
        xmin, xmax = min(xs), max(max(xs), min(xs) + 1)
        parts = [f'<div class="card"><h3>{title}</h3><svg viewBox="0 0 {w} {h}">']
        parts.append(f'<line x1="{pad}" y1="{h-pad}" x2="{w-12}" y2="{h-pad}" stroke="#555"/>')
        parts.append(f'<line x1="{pad}" y1="12" x2="{pad}" y2="{h-pad}" stroke="#555"/>')
        for label, color, ys in series:
            pts = []
            for x, y in zip(xs, ys):
                px = pad + (x - xmin) / (xmax - xmin) * (w - pad - 16)
                py = (h - pad) - (max(ymin, min(ymax, y)) - ymin) / max(1e-6, ymax - ymin) * (h - pad - 20)
                pts.append(f"{px:.1f},{py:.1f}")
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>')
        leg = " · ".join(f'<span style="color:{c}">■ {l}</span>' for l, c, _ in series)
        parts.append(f'</svg><div class="leg">{leg}</div></div>')
        return "".join(parts)

    c1 = _svg_chart(
        "Egitim Penceresi (Son 160 Bolum %)",
        [
            ("Dusurme%", "#22c55e", [r["win_pct"] for r in history]),
            ("Hayatta%", "#38bdf8", [r["survive_pct"] for r in history]),
            ("Berabere%", "#f59e0b", [r["draw_pct"] for r in history]),
        ],
        0, 100,
    )
    c2 = _svg_chart(
        "Ortalama Odul & Duz Ucus%",
        [
            ("Odul (x50+50)", "#a78bfa", [r["avg_reward"] * 50.0 + 50.0 for r in history]),
            ("Duz%", "#34d399", [r["straight_pct"] for r in history]),
        ],
        0, 100,
    )
    rows_html = "\n".join(
        f"<tr><td>{r['steps']:,}</td><td>{r['episodes']}</td><td>{r['win_pct']:.1f}%</td>"
        f"<td>{r['survive_pct']:.1f}%</td><td>{r['draw_pct']:.1f}%</td><td>{r['avg_shots']:.2f}</td>"
        f"<td>{r['avg_reward']:+.2f}</td><td>{r['straight_pct']:.1f}%</td></tr>"
        for r in history[-40:]
    )
    html = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>ajan_v5.0 Egitim Raporu</title>
<style>body{{font-family:system-ui;background:#0f172a;color:#e2e8f0;margin:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}}
.card{{background:#1e293b;border-radius:10px;padding:14px}} svg{{width:100%;height:auto}}
.leg{{font-size:13px;margin-top:6px}} table{{width:100%;border-collapse:collapse;margin-top:18px;font-size:13px}}
th,td{{border-bottom:1px solid #334155;padding:6px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}}</style></head>
<body><h2>ajan_v5.0 (2D, 10 km) — Canli Egitim Raporu</h2><div class="grid">{c1}{c2}</div>
<table><thead><tr><th>Adim</th><th>Toplam Blm</th><th>Dus%</th><th>Hayatta%</th><th>Ber%</th><th>Atis</th><th>Odul</th><th>Duz%</th></tr></thead>
<tbody>{rows_html}</tbody></table></body></html>"""
    out_path.write_text(html, encoding="utf-8")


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
        sp_interval: int = 100_000,
        eval_interval: int = 250_000,
        eval_workers: int = 12,
        phase_label: str = "A3-PPO",
    ):
        super().__init__()
        self.run_dir = run_dir
        self.self_play_dir = self_play_dir
        self.iosm_dir = iosm_dir
        self.pfsp_stats_file = pfsp_stats_file
        self.sp_interval = sp_interval
        self.eval_interval = eval_interval
        self.eval_workers = eval_workers
        self.phase_label = phase_label

        self.window = collections.deque(maxlen=160)
        self.total_episodes = 0
        self.opp_ema: dict[str, float] = {}
        self.history: list[dict] = []
        self.next_sp_step = sp_interval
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

        row = {
            "steps": int(self.num_timesteps),
            "episodes": int(self.total_episodes),
            "win_pct": round(win_pct, 1),
            "survive_pct": round(surv_pct, 1),
            "draw_pct": round(draw_pct, 1),
            "avg_shots": round(avg_shots, 2),
            "avg_reward": round(avg_rew, 3),
            "straight_pct": round(straight_pct, 1),
        }
        self.history.append(row)
        with (self.run_dir / "egitim_gunlugu.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        _write_html_report(self.history, self.run_dir / "rapor.html")

        if self.sp_interval > 0 and self.num_timesteps >= self.next_sp_step:
            sp_path = self.self_play_dir / f"sp_{self.num_timesteps // 1000}k.zip"
            self.model.save(str(sp_path))
            print(f"  >> Self-Play havuzuna eklendi: {sp_path.name}", flush=True)
            self.next_sp_step += self.sp_interval

        if self.eval_interval > 0 and self.num_timesteps >= self.next_eval_step:
            ckpt = self.run_dir / "checkpoints" / f"ajan_v5_{self.num_timesteps // 1000}k.zip"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(ckpt))
            report = evaluate_model(ckpt, iosm_dir=self.iosm_dir, workers=self.eval_workers, quiet=True)
            print(format_report(report), flush=True)
            (ckpt.with_suffix(".karne.json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
            self.next_eval_step += self.eval_interval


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
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--kl-decay-steps", type=int, default=300_000)
    parser.add_argument("--eval-interval", type=int, default=250_000)
    parser.add_argument("--eval-workers", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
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
        kl_decay_steps=args.kl_decay_steps,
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
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh, share_features_extractor=False),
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
            pfsp_stats_file=pfsp_file, sp_interval=0, eval_interval=0, phase_label="A2-WARM",
        )
        model.learn(total_timesteps=args.warmup_steps, callback=cb_warm, reset_num_timesteps=True)
        set_actor_trainable(model.policy, True)
        model.save(str(args.run_dir / "after_warmup.zip"))

    # === ASAMA 3: 2D PPO + KL-CAPASI + PFSP/IOSM/6 C++ ===
    if args.total_steps > 0:
        print(f"\n=== ASAMA 3: 2D PPO ({args.total_steps:,} karar, KL {args.kl_beta} -> 0 ilk {args.kl_decay_steps:,}) ===", flush=True)
        cb_main = V5MonitorCallback(
            run_dir=args.run_dir, self_play_dir=sp_dir, iosm_dir=args.iosm_dir,
            pfsp_stats_file=pfsp_file, sp_interval=100_000, eval_interval=args.eval_interval,
            eval_workers=args.eval_workers, phase_label="A3-PPO",
        )
        model.learn(total_timesteps=args.total_steps, callback=cb_main, reset_num_timesteps=True)
        final_path = args.run_dir / "ajan_v5_final.zip"
        model.save(str(final_path))
        print(f"\nEgitim tamamlandi: {final_path}")
    vec_env.close()


if __name__ == "__main__":
    main()
