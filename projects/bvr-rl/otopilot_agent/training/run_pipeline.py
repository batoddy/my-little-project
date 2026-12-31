r"""Tek komutla uctan uca ajan egitim hattini (BC veri -> BC egitim -> Elo/Karne -> PPO) sirayla calistirir.

Kullanim (workspace-sade klasorunden):
  # Tum adimlari (1a -> 1b -> 2a -> 2b -> 3a -> 3b -> 4) sirayla calistir:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\run_pipeline.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml

  # Once sadece plani gor (hicbir sey calistirmaz):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\run_pipeline.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml --dry-run

  # BC + Elo + Karne bitince dur (PPO'ya gecmeden sonuclari incelemek icin):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\training\run_pipeline.py `
      --config ajanlar\ajan_v6\v6.0\config.yaml --stop-after bc-eval

  # Yarim kalirsa ayni komutu tekrar calistir: tamamlanmis adimlari otomatik atlar.
  # Zorla bastan calistirmak icin --force ekle.
"""
from __future__ import annotations

import argparse
import datetime
import subprocess
import sys
import time
from pathlib import Path

from otopilot_agent.env.config import load_agent_config
from otopilot_agent.env.scenarios import CPP_PRESETS

SCRIPT_ROOT = Path(__file__).resolve().parent.parent
COLLECT_BC = SCRIPT_ROOT / "eval" / "collect_bc.py"
TRAIN_BC = SCRIPT_ROOT / "training" / "train_bc.py"
ELO_SCRIPT = SCRIPT_ROOT / "eval" / "elo.py"
EVAL_SCRIPT = SCRIPT_ROOT / "eval" / "eval.py"
TRAIN_PPO = SCRIPT_ROOT / "training" / "train_ppo.py"

STAGE_GROUPS = ("bc-data", "bc-train", "bc-eval", "ppo")
IOSM_SAVE_EPOCHS = (3, 10, 25)


def _fmt_dur(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}sa {m:02d}dk {sec:02d}sn"
    if m > 0:
        return f"{m}dk {sec:02d}sn"
    return f"{sec}sn"


def _log_line(log_path: Path | None, msg: str) -> None:
    print(msg, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


def _build_steps(args) -> tuple[list[dict], Path]:
    cfg_path = Path(args.config)
    cfg = load_agent_config(cfg_path)
    base_dir = cfg.kosu_klasoru.parent
    bc_data_dir = base_dir / "bc_data"
    iosm_dir = cfg.iosm_klasoru
    bc_model = cfg.baslangic_bc_modeli or (base_dir / "models" / "bc_init.zip")
    workers = args.workers if args.workers is not None else cfg.egitim.sinav_isci_sayisi
    n_envs = args.n_envs if args.n_envs is not None else cfg.egitim.paralel_ortam_sayisi
    py = sys.executable

    steps: list[dict] = []

    # --- 1a) 6'li IOSM BC verisi (eksik pilot bazinda devam edilebilir) ---
    missing_iosm_data = [
        (idx, p, bc_data_dir / f"iosm_{p}.npz")
        for idx, p in enumerate(CPP_PRESETS)
        if args.force or not (bc_data_dir / f"iosm_{p}.npz").is_file()
    ]
    if not missing_iosm_data:
        steps.append({
            "id": "1a_iosm_veri",
            "group": "bc-data",
            "title": f"6'li IOSM BC verisi ({args.iosm_episodes} ucus/pilot)",
            "skip": True,
            "reason": f"6/6 .npz hazir ({bc_data_dir})",
            "cmds": [],
        })
    elif len(missing_iosm_data) == len(CPP_PRESETS):
        steps.append({
            "id": "1a_iosm_veri",
            "group": "bc-data",
            "title": f"6'li IOSM BC verisi ({args.iosm_episodes} ucus/pilot)",
            "skip": False,
            "reason": "",
            "cmds": [[
                py, str(COLLECT_BC),
                "--config", str(cfg_path),
                "--all-iosm",
                "--episodes", str(args.iosm_episodes),
                "--dart", "0.0",
                "--workers", str(workers),
                "--out-dir", str(bc_data_dir),
            ]],
        })
    else:
        cmds = [
            [
                py, str(COLLECT_BC),
                "--config", str(cfg_path),
                "--teacher", preset,
                "--episodes", str(args.iosm_episodes),
                "--dart", "0.0",
                "--workers", str(workers),
                "--seed", str(1000 + idx * 10000),
                "--out", str(npz_path),
            ]
            for idx, preset, npz_path in missing_iosm_data
        ]
        names = ", ".join(p for _, p, _ in missing_iosm_data)
        steps.append({
            "id": "1a_iosm_veri",
            "group": "bc-data",
            "title": f"Eksik IOSM BC verileri ({names})",
            "skip": False,
            "reason": "",
            "cmds": cmds,
        })

    # --- 1b) Ana ajan BC verisi (standart_skate, DART=0.08) ---
    main_npz = bc_data_dir / "main_standart_skate.npz"
    steps.append({
        "id": "1b_ana_veri",
        "group": "bc-data",
        "title": f"Ana ajan BC verisi (standart_skate, {args.main_episodes} ucus, DART=0.08)",
        "skip": (not args.force) and main_npz.is_file(),
        "reason": f"hazir ({main_npz})",
        "cmds": [[
            py, str(COLLECT_BC),
            "--config", str(cfg_path),
            "--teacher", "standart_skate",
            "--episodes", str(args.main_episodes),
            "--dart", "0.08",
            "--workers", str(workers),
            "--out", str(main_npz),
        ]],
    })

    # --- 2a) 6'li IOSM BC egitimi (ep3, ep10, ep25 = 18 model) ---
    def _iosm_done(preset: str) -> bool:
        needed = [iosm_dir / f"iosm_{preset}.zip"] + [
            iosm_dir / f"iosm_{preset}_ep{ep}.zip" for ep in IOSM_SAVE_EPOCHS
        ]
        return all(p.is_file() for p in needed)

    missing_iosm_models = [
        (idx, p) for idx, p in enumerate(CPP_PRESETS) if args.force or not _iosm_done(p)
    ]
    save_ep_str = ",".join(str(e) for e in IOSM_SAVE_EPOCHS)
    if not missing_iosm_models:
        steps.append({
            "id": "2a_iosm_bc",
            "group": "bc-train",
            "title": "6'li IOSM BC egitimi (18 model: ep3/10/25)",
            "skip": True,
            "reason": f"6/6 pilot hazir ({iosm_dir})",
            "cmds": [],
        })
    elif len(missing_iosm_models) == len(CPP_PRESETS):
        steps.append({
            "id": "2a_iosm_bc",
            "group": "bc-train",
            "title": "6'li IOSM BC egitimi (18 model: ep3/10/25)",
            "skip": False,
            "reason": "",
            "cmds": [[
                py, str(TRAIN_BC),
                "--config", str(cfg_path),
                "--all-iosm-dir", str(bc_data_dir),
                "--out-dir", str(iosm_dir),
                "--epochs", "25",
                "--save-epochs", save_ep_str,
            ]],
        })
    else:
        cmds = [
            [
                py, str(TRAIN_BC),
                "--config", str(cfg_path),
                "--data", str(bc_data_dir / f"iosm_{preset}.npz"),
                "--out", str(iosm_dir / f"iosm_{preset}.zip"),
                "--epochs", "25",
                "--save-epochs", save_ep_str,
                "--seed", str(idx),
            ]
            for idx, preset in missing_iosm_models
        ]
        names = ", ".join(p for _, p in missing_iosm_models)
        steps.append({
            "id": "2a_iosm_bc",
            "group": "bc-train",
            "title": f"Eksik IOSM BC egitimleri ({names})",
            "skip": False,
            "reason": "",
            "cmds": cmds,
        })

    # --- 2b) Ana ajan BC on-egitimi (bc_init.zip) ---
    steps.append({
        "id": "2b_ana_bc",
        "group": "bc-train",
        "title": f"Ana ajan BC egitimi ({bc_model.name}, 30 epoch)",
        "skip": (not args.force) and bc_model.is_file(),
        "reason": f"hazir ({bc_model})",
        "cmds": [[
            py, str(TRAIN_BC),
            "--config", str(cfg_path),
            "--data", str(main_npz),
            "--out", str(bc_model),
            "--epochs", "30",
        ]],
    })

    # --- 3a) IOSM Elo kalite kontrolu ---
    elo_out = base_dir / "eval" / "iosm_check" / "elo_ozet.txt"
    steps.append({
        "id": "3a_iosm_elo",
        "group": "bc-eval",
        "title": "18 IOSM merdiven & Elo kalite kontrolu",
        "skip": (not args.force) and elo_out.is_file(),
        "reason": f"hazir ({elo_out})",
        "cmds": [[
            py, str(ELO_SCRIPT),
            "--config", str(cfg_path),
            "--mode", "iosm-check",
            "--bc-model", str(bc_model),
            "--workers", str(workers),
        ]],
    })

    # --- 3b) bc_init baslangic karnesi ---
    bc_karne = (
        bc_model.parent / "bc_baslangic_karne.json"
        if bc_model.stem == "bc_init"
        else bc_model.with_suffix(".karne.json")
    )
    steps.append({
        "id": "3b_bc_sinav",
        "group": "bc-eval",
        "title": f"{bc_model.name} baslangic karnesi (60 C++ + 30 IOSM + kayit)",
        "skip": (not args.force) and bc_karne.is_file(),
        "reason": f"hazir ({bc_karne})",
        "cmds": [[
            py, str(EVAL_SCRIPT),
            "--config", str(cfg_path),
            "--model", str(bc_model),
            "--workers", str(workers),
            "--record",
        ]],
    })

    # --- 4) Asama 2 (Kritik On-Isitma) + Asama 3 (PPO) ---
    model_prefix = "ajan_v6" if cfg.ag_mimarisi.mimari_tipi == "gru" else "ajan_v5"
    final_zip = cfg.kosu_klasoru / f"{model_prefix}_final.zip"
    ppo_cmd = [py, str(TRAIN_PPO), "--config", str(cfg_path)]
    if args.n_envs is not None:
        ppo_cmd += ["--n-envs", str(n_envs)]
    if args.workers is not None:
        ppo_cmd += ["--eval-workers", str(workers)]
    if args.overwrite or args.force:
        ppo_cmd.append("--overwrite")
    steps.append({
        "id": "4_ppo",
        "group": "ppo",
        "title": f"Asama 2 (Isitma {cfg.egitim.kritik_on_isitma_adimi:,}) + Asama 3 (PPO {cfg.egitim.toplam_ppo_adimi:,})",
        "skip": (not args.force) and final_zip.is_file(),
        "reason": f"hazir ({final_zip})",
        "cmds": [ppo_cmd],
    })

    stop_idx = STAGE_GROUPS.index(args.stop_after)
    selected = [s for s in steps if STAGE_GROUPS.index(s["group"]) <= stop_idx]
    log_path = base_dir / f"pipeline_{cfg.kosu_klasoru.name}.log"
    return selected, log_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ajan egitim hattinin tum adimlarini (BC veri -> BC egitim -> Elo/Karne -> PPO) sirayla calistirir."
    )
    parser.add_argument("--config", type=Path, required=True, help="Yapilandirma YAML dosyasi (orn. ajanlar/ajan_v6/v6.0/config.yaml).")
    parser.add_argument("--workers", type=int, default=None, help="Veri toplama / Elo / sinav paralel isci sayisi (varsayilan: config.yaml).")
    parser.add_argument("--n-envs", type=int, default=None, help="PPO paralel ortam sayisi (varsayilan: config.yaml).")
    parser.add_argument("--iosm-episodes", type=int, default=300, help="IOSM pilot basina BC ucus sayisi (varsayilan: 300).")
    parser.add_argument("--main-episodes", type=int, default=1500, help="Ana ajan (standart_skate) BC ucus sayisi (varsayilan: 1500).")
    parser.add_argument(
        "--stop-after",
        choices=STAGE_GROUPS,
        default="ppo",
        help="Belirtilen asama sonunda dur (bc-data | bc-train | bc-eval | ppo). Varsayilan: ppo.",
    )
    parser.add_argument("--force", action="store_true", help="Mevcut ciktilari atlamadan tum secili adimlari bastan calistir.")
    parser.add_argument("--overwrite", action="store_true", help="PPO kosu klasoru doluysa train_ppo.py'ye --overwrite aktar.")
    parser.add_argument("--dry-run", action="store_true", help="Hicbir komut calistirmadan sadece plani ve komutlari yazdir.")
    args = parser.parse_args()

    steps, log_path = _build_steps(args)
    active_log = None if args.dry_run else log_path
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    _log_line(active_log, "\n" + "=" * 78)
    _log_line(active_log, f"EGITIM HATTI BASLIYOR | {now} | config={args.config} | stop_after={args.stop_after}")
    _log_line(active_log, "=" * 78)
    for i, s in enumerate(steps, 1):
        badge = "[ATLA]    " if s["skip"] else "[CALISTIR]"
        extra = f" -> {s['reason']}" if s["skip"] else ""
        _log_line(active_log, f"  {i}/{len(steps)} {badge} {s['id']:<14} | {s['title']}{extra}")
    _log_line(active_log, "")

    if args.dry_run:
        for i, s in enumerate(steps, 1):
            if s["skip"]:
                continue
            print(f"# [{i}/{len(steps)}] {s['id']}: {s['title']}")
            for cmd in s["cmds"]:
                print("  " + subprocess.list2cmdline(cmd))
        return

    t_all = time.time()
    for i, s in enumerate(steps, 1):
        if s["skip"]:
            _log_line(active_log, f"[{i}/{len(steps)}] ATLANDI: {s['id']} ({s['reason']})")
            continue

        _log_line(active_log, "\n" + "-" * 78)
        _log_line(active_log, f"[{i}/{len(steps)}] BASLADI: {s['id']} — {s['title']} ({datetime.datetime.now().strftime('%H:%M:%S')})")
        _log_line(active_log, "-" * 78)
        t0 = time.time()
        for cmd in s["cmds"]:
            _log_line(active_log, f"$ {subprocess.list2cmdline(cmd)}")
            res = subprocess.run(cmd)
            if res.returncode != 0:
                _log_line(
                    active_log,
                    f"\nHATA: {s['id']} basarisiz oldu (cikis kodu={res.returncode}, sure={_fmt_dur(time.time() - t0)}).",
                )
                sys.exit(res.returncode)
        _log_line(active_log, f"[{i}/{len(steps)}] TAMAMLANDI: {s['id']} ({_fmt_dur(time.time() - t0)})")

    _log_line(active_log, "\n" + "=" * 78)
    _log_line(active_log, f"TUM ADIMLAR TAMAMLANDI | toplam sure={_fmt_dur(time.time() - t_all)} | gunluk={log_path}")
    _log_line(active_log, "=" * 78)


if __name__ == "__main__":
    main()
