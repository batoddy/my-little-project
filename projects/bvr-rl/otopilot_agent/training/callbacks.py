"""ajan_v5 egitim izleme callback'i (PFSP istatistigi, 50k mini-sinav, 250k tam karne + self-play kalite kapisi)."""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from otopilot_agent.env.config import AgentConfig
from otopilot_agent.env.scenarios import exam_geometries
from otopilot_agent.eval.eval import RECORD_GEOM_INDICES, _run_eval_match, evaluate_mini, evaluate_model, format_report
from otopilot_agent.report.report import generate_v5_report
from simulator.scenario import RECORDINGS_DIRECTORY


class TeeStream:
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


class V5MonitorCallback(BaseCallback):
    """Her rollout'ta canli ozet basar, PFSP EMA'sini gunceller, 50k'da mini-sinav + rontgen,
    250k'da 60+30 maclik tam karne, self-play kalite kapisi ve BVR-Viewer kaydi alir."""

    def __init__(
        self,
        *,
        run_dir: Path,
        self_play_dir: Path,
        iosm_dir: Path | None,
        pfsp_stats_file: Path,
        sp_min_survive: float = 65.0,
        sp_min_reward: float = -0.60,
        mini_eval_interval: int = 50_000,
        eval_interval: int = 250_000,
        eval_workers: int = 12,
        record_eval: bool = True,
        bc_ref_path: Path | None = None,
        phase_label: str = "A3-PPO",
        config: AgentConfig | None = None,
        model_prefix: str = "ajan_v5",
    ):
        super().__init__()
        self.run_dir = run_dir
        self.self_play_dir = self_play_dir
        self.iosm_dir = iosm_dir
        self.pfsp_stats_file = pfsp_stats_file
        self.sp_min_survive = sp_min_survive
        self.sp_min_reward = sp_min_reward
        self.mini_eval_interval = mini_eval_interval
        self.eval_interval = eval_interval
        self.eval_workers = eval_workers
        self.record_eval = record_eval
        self.bc_ref_path = bc_ref_path
        self.phase_label = phase_label
        self.config = config
        self.model_prefix = model_prefix

        self.window = collections.deque(maxlen=160)
        self.total_episodes = 0
        self.opp_ema: dict[str, float] = {}
        self.history: list[dict] = []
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
        self._log_rollout_row()

        ran_full_eval = False
        if self.eval_interval > 0 and self.num_timesteps >= self.next_eval_step:
            ran_full_eval = True
            self._run_full_checkpoint_eval()
            while self.next_eval_step <= self.num_timesteps:
                self.next_eval_step += self.eval_interval

        if self.mini_eval_interval > 0 and self.num_timesteps >= self.next_mini_step:
            while self.next_mini_step <= self.num_timesteps:
                self.next_mini_step += self.mini_eval_interval
            if not ran_full_eval:
                self._run_mini_eval()

    def _log_rollout_row(self) -> None:
        n = len(self.window)
        win_pct = 100.0 * sum(e["outcome"] == "win" for e in self.window) / n
        surv_pct = 100.0 * sum(e["outcome"] in ("win", "draw") for e in self.window) / n
        loss_pct = 100.0 * sum(e["outcome"] == "loss" for e in self.window) / n
        trade_pct = 100.0 * sum(e["outcome"] == "trade" for e in self.window) / n
        draw_pct = 100.0 * sum(e["outcome"] == "draw" for e in self.window) / n
        avg_shots = sum(e["shots"] for e in self.window) / n
        avg_rew = sum(e["total_reward"] for e in self.window) / n
        avg_time_s = sum(e.get("time_s", 0.0) for e in self.window) / n
        straight_pct = sum(e["straight_pct"] for e in self.window) / n
        elapsed = time.time() - self.t0
        sps = self.num_timesteps / max(1.0, elapsed)
        beta = float(getattr(self.model, "current_kl_beta", 0.0))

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
            "loss_pct": round(loss_pct, 1),
            "trade_pct": round(trade_pct, 1),
            "draw_pct": round(draw_pct, 1),
            "avg_shots": round(avg_shots, 2),
            "avg_time_s": round(avg_time_s, 1),
            "avg_reward": round(avg_rew, 3),
            "straight_pct": round(straight_pct, 1),
            "kl_beta": round(beta, 4),
            "kl_value": round(float(getattr(self.model, "last_kl_value", 0.0)), 4),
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

    def _run_full_checkpoint_eval(self) -> None:
        step_k = self.num_timesteps // 1000
        ckpt = self.run_dir / "checkpoints" / f"{self.model_prefix}_{step_k}k.zip"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(ckpt))
        rec_dir = (Path(RECORDINGS_DIRECTORY) / self.model_prefix / self.run_dir.name / f"ppo_{step_k}k") if self.record_eval else None
        report = evaluate_model(ckpt, iosm_dir=self.iosm_dir, workers=self.eval_workers, record_dir=rec_dir, quiet=True, config=self.config)
        print(format_report(report), flush=True)
        if rec_dir:
            print(f"  >> BVR-Viewer sinav kayitlari: {rec_dir}", flush=True)
            self._record_self_play_samples(ckpt, rec_dir)
        ckpt.with_suffix(".karne.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        # Sensörlü v6'da adil IOSM sinavini (yoksa C++ 60'i) kalite kapisi olarak kullan
        iosm_tot = (report.get("iosm_30") or {}).get("total")
        cpp_tot = (report.get("cpp_60") or {}).get("total")
        gate_tot = iosm_tot if (self.config and self.config.ortam.gercekci_sensorler and iosm_tot) else cpp_tot
        if gate_tot is not None:
            surv = float(gate_tot["survive_pct"])
            rew = float(gate_tot["avg_reward"])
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

    def _run_mini_eval(self) -> None:
        tmp_zip = self.run_dir / "_mini_tmp.zip"
        self.model.save(str(tmp_zip))
        mini = evaluate_mini(
            tmp_zip,
            workers=self.eval_workers,
            bc_model_path=self.bc_ref_path or Path("ajanlar/ajan_v5/models/bc_init.zip"),
            config=self.config,
        )
        tmp_zip.unlink(missing_ok=True)
        mini["steps"] = int(self.num_timesteps)
        with (self.run_dir / "mini_sinavlar.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(mini) + "\n")
        c12 = mini["cpp_12"]
        drift = (mini.get("xray") or {}).get("bc_drift") or {}
        print(
            f"  >> [MINI-SINAV {self.num_timesteps//1000}k | 12 C++ ({mini['elapsed_s']:.0f}s)] "
            f"dus %{c12['win_pct']:4.1f} olm %{c12['loss_pct']:4.1f} odul {c12['avg_reward']:+5.2f} "
            f"| KL_donus={drift.get('kl_turn', 0):.3f} BC_fark=%{drift.get('diff_turn_no_threat_pct', 0):.1f}",
            flush=True,
        )
        generate_v5_report(self.run_dir)

    def _record_self_play_samples(self, ckpt: Path, rec_dir: Path) -> None:
        """Self-Play havuzundaki en guncel rakibe (veya ilk checkpoint'te kendine) karsi 2 BVR-Viewer kaydi alir."""
        sp_models = sorted(self.self_play_dir.glob("sp_*.zip"), key=lambda p: p.stat().st_mtime)
        opp_zip = sp_models[-1] if sp_models else ckpt
        opp_label = opp_zip.stem if sp_models else "mirror"
        sensors = bool(self.config.ortam.gercekci_sensorler) if self.config else False
        sensor_cfg = self.config.sensorler.to_sim_world_dict() if (self.config and sensors) else None
        geoms_10, _ = exam_geometries(sensors)
        for gi in RECORD_GEOM_INDICES:
            try:
                _run_eval_match(
                    (str(ckpt), "selfplay", str(opp_zip), f"selfplay_{opp_label}", geoms_10[gi], 900 + gi, str(rec_dir), True, sensors, sensor_cfg)
                )
            except Exception as exc:
                print(f"  >> Self-Play kayit uyarisi ({opp_label}, geom={gi}): {exc}", flush=True)
