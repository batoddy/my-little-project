"""Tek bir RL modelini (9×3×2) sabit hedef sınavında (target_exam.yaml)
ya da 24 uçuşluk bağımsız testte (tohum 5000) paralel değerlendirir ve tüm uçuşları kaydeder.

Kullanım (workspace-sade içinden):
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\eval.py recordings\\agent\\<deney>\\7_normal_dusman_genel\\modeller\\best_model.zip
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\eval.py <model.zip> --mode test --red pilot_v4.1
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\eval.py <model1.zip> --red model:<model2.zip>
"""
import argparse
import csv
import datetime
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bvr_pilots import engagement
from bvr_pilots.controller import PilotController, new_picture
from bvr_pilots.pilot_file import pilot_from_file
from otopilot_agent.analyse.eval_report import write_eval_html
from otopilot_agent.bridge.controllers import model_controller
from otopilot_agent.bridge.episode_sampler import EXAM_SEED, TEST_SEED, exam_episode, target_episode
from otopilot_agent.env import conditions
from otopilot_agent.env.combat_env import enemy_filename_tag
from otopilot_agent.env.conditions import FIRED_STATES, hit_count, pitbull_count
from otopilot_agent.env.reward import REWARD_PARTS, MissileLedger, event_counts, event_reward, launch_reward, step_reward
from otopilot_agent.recording.episode_recorder import RECORDINGS_DIRECTORY, make_recorder
from otopilot_agent.settings import load_common, load_stage, load_target_exam
from simulator.session import Session


def _fired_count(picture):
    return sum(missile.state in FIRED_STATES for missile in picture.own_missiles)


def _in_flight(picture):
    return any(missile.state == "in_flight" for missile in picture.own_missiles)


def _outcome(blue_pic, red_pic):
    if (blue_pic.health <= 0):
        return "vuruldu"
    if (red_pic.health <= 0):
        return "düşürdü"
    if (_fired_count(red_pic) == 0):
        return "atış yok"
    return "kaçtı"


def _run_one_flight(job):
    torch.set_num_threads(1)
    idx, total, mode, stage_name, model_path, red_spec, out_dir_str, seed_base = job
    common = load_common()
    stage = load_stage(stage_name)

    if (mode == "target"):
        texam = load_target_exam()
        flight = texam.flights[idx]
        setup = target_episode(stage, texam, flight, common, EXAM_SEED + idx)
        fire_limit_s = texam.fire_time_limit_s
    else:
        setup = exam_episode(stage, common, idx, total, seed_base=seed_base)
        fire_limit_s = stage.episode.fire_time_limit_s

    scenario = setup.scenario
    blue_ctrl = model_controller(common.agent_id, scenario, model_path, stage=stage_name)

    if (red_spec and red_spec.startswith("model:")):
        red_model = red_spec[len("model:"):]
        red_ctrl = model_controller(common.enemy_id, scenario, red_model, stage=stage_name)
        enemy_desc = f"model ({Path(red_model).parent.name})"
    elif (red_spec):
        seed = (EXAM_SEED + idx) if (mode == "target") else (seed_base + idx)
        doc_idx = load_target_exam().flights[idx].doctrine_index if (mode == "target") else idx
        pilot, desc = pilot_from_file(red_spec, np.random.default_rng(seed), doc_idx)
        red_ctrl = PilotController(common.enemy_id, pilot, new_picture(scenario, common.missile_slots), is_recording=True)
        enemy_desc = desc
    else:
        red_ctrl = PilotController(common.enemy_id, setup.enemy_pilot, new_picture(scenario, common.missile_slots), is_recording=True)
        enemy_desc = setup.enemy_description

    tag = enemy_filename_tag(enemy_desc)
    rec_path = Path(out_dir_str) / "ucuslar" / f"{idx + 1:02d}_{tag}"
    recorder = make_recorder(scenario, rec_path)
    session = Session(scenario, {common.agent_id: blue_ctrl, common.enemy_id: red_ctrl}, recorder=recorder)
    session.start()

    runner = SimpleNamespace(
        pictures={common.agent_id: blue_ctrl.picture, common.enemy_id: red_ctrl.picture},
        session=session,
        is_over=False,
    )
    ep_cfg = SimpleNamespace(fire_time_limit_s=fire_limit_s)
    reward_totals = Counter({part: 0.0 for part in REWARD_PARTS})
    launch_ratios = []
    launch_ranges_nm = []
    prev_counts = event_counts(runner, common)
    missile_ledger = MissileLedger()
    prev_fired = _fired_count(blue_ctrl.picture)
    prev_action = getattr(blue_ctrl.pilot, "last_action", None)
    prev_throttle = getattr(blue_ctrl.pilot, "last_throttle", None)
    pending_launches = []
    tick = 0

    try:
        while (not session.is_over):
            session.step()
            tick += 1
            bp, rp = blue_ctrl.picture, red_ctrl.picture
            runner.is_over = session.is_over

            cur_fired = _fired_count(bp)
            if cur_fired > prev_fired:
                for _ in range(cur_fired - prev_fired):
                    ata = bp.ata_deg if bp.has_enemy else 180.0
                    pending_launches.append(SimpleNamespace(ata_deg=ata))
                    if bp.has_enemy:
                        rmax = engagement.wez_max_nm(bp.own, bp.enemy)
                        launch_ratios.append(bp.range_3d_nm / max(rmax, 1e-3))
                        launch_ranges_nm.append(bp.range_3d_nm)
                prev_fired = cur_fired

            is_done = (
                conditions.is_terminated(runner, common, ep_cfg)
                or conditions.is_truncated(runner, common, ep_cfg)
            )
            if (tick % common.decision_ticks == 0) or is_done:
                cur_action = getattr(blue_ctrl.pilot, "last_action", None)
                cur_throttle = getattr(blue_ctrl.pilot, "last_throttle", None)
                is_m_sw = (prev_action is not None and cur_action is not None and cur_action != prev_action)
                is_t_sw = (prev_throttle is not None and cur_throttle is not None and cur_throttle != prev_throttle)
                prev_action, prev_throttle = cur_action, cur_throttle

                cur_counts = event_counts(runner, common)
                parts = {}
                parts.update(event_reward(prev_counts, cur_counts, common.reward))
                parts.update(launch_reward(pending_launches, common.reward))
                parts.update(step_reward(runner, common, ep_cfg, common.reward, is_m_sw, is_t_sw))
                parts.update(missile_ledger.step(runner, common, ep_cfg, common.reward))
                for k, v in parts.items():
                    reward_totals[k] += v
                prev_counts = cur_counts
                pending_launches = []

            if is_done:
                break
    finally:
        recorder.close()

    bp, rp = blue_ctrl.picture, red_ctrl.picture
    shots = _fired_count(bp)
    total_reward = sum(reward_totals.values())
    row = dict(
        index=idx + 1,
        start_range_nm=round(setup.start_range_nm, 1),
        enemy=enemy_desc,
        outcome=_outcome(bp, rp),
        time_s=round(bp.time_s, 1),
        reward=round(total_reward, 3),
        shots=shots,
        launch_ratios=" ".join(f"{r:.2f}" for r in launch_ratios),
        launch_ranges_nm=" ".join(f"{r:.1f}" for r in launch_ranges_nm),
        pitbull=pitbull_count(bp),
        hits=hit_count(bp),
        red_shots=_fired_count(rp),
        folder=rec_path.name,
    )
    for part in REWARD_PARTS:
        row[f"ödül: {part}"] = round(reward_totals[part], 3)
    return row


def main():
    parser = argparse.ArgumentParser(description="Seçilen RL modelini değerlendirir ve tüm uçuşları kaydeder.")
    parser.add_argument("model", help="Model .zip yolu (ör. recordings/agent/<deney>/7_normal_dusman_genel/modeller/best_model.zip)")
    parser.add_argument("--mode", choices=("target", "test"), default="target",
                        help="target: 18 sabit hedef uçuşu (target_exam.yaml), test: 24 bağımsız uçuş (tohum 5000)")
    parser.add_argument("--stage", default="7_normal_dusman_genel", help="Test aşaması (varsayılan: 7_normal_dusman_genel)")
    parser.add_argument("--red", default=None, help="Kırmızının pilot dosyası (pilot_v4.1 / pilot_temel ya da bir .yaml yolu) ya da model:<yol.zip>")
    parser.add_argument("--name", default=None, help="Kayıt klasör adı (varsayılan: otomatik)")
    parser.add_argument("--workers", type=int, default=14, help="Paralel işlem sayısı")
    args = parser.parse_args()

    model_path = str(Path(args.model).resolve())
    if not Path(model_path).is_file():
        raise SystemExit(f"Model dosyası bulunamadı: {model_path}")
    if args.red and args.red.startswith("model:"):
        red_model_path = Path(args.red[len("model:"):]).resolve()
        if not red_model_path.is_file():
            raise SystemExit(f"Kırmızı model dosyası bulunamadı: {red_model_path}")

    total = len(load_target_exam().flights) if (args.mode == "target") else load_common().test_exam_flights
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_tag = Path(model_path).parent.name
    red_tag = enemy_filename_tag(args.red or "default")
    run_name = args.name or f"{model_tag}_{args.mode}_{red_tag}_{stamp}"
    out_dir = RECORDINGS_DIRECTORY / "evaluations" / run_name
    out_dir.mkdir(parents=True, exist_ok=False)

    jobs = [(i, total, args.mode, args.stage, model_path, args.red, str(out_dir), TEST_SEED) for i in range(total)]
    t0 = time.perf_counter()
    print(f"Değerlendirme başlıyor: {model_tag} | mod={args.mode} ({total} uçuş) | kırmızı={args.red or 'varsayılan'}", flush=True)

    with ProcessPoolExecutor(max_workers=min(args.workers, total)) as pool:
        results = list(pool.map(_run_one_flight, jobs))

    elapsed = time.perf_counter() - t0
    wins = sum(r["outcome"] == "düşürdü" for r in results)
    losses = sum(r["outcome"] == "vuruldu" for r in results)
    escaped = sum(r["outcome"] == "kaçtı" for r in results)
    no_fire = sum(r["outcome"] == "atış yok" for r in results)
    tot_shots = sum(r["shots"] for r in results)
    tot_pit = sum(r["pitbull"] for r in results)
    tot_hit = sum(r["hits"] for r in results)
    avg_s = sum(r["time_s"] for r in results) / len(results)

    lines = [
        f"Model : {model_path}",
        f"Mod   : {args.mode} ({total} uçuş) | Kırmızı: {args.red or 'varsayılan'} | Süre: {elapsed:.1f} s",
        f"Sonuç : başarı %{wins/total*100:.0f} (düşürdü {wins}, vuruldu {losses}, kaçtı {escaped}, atış yok {no_fire})",
        f"Füze  : atış {tot_shots} ({tot_shots/total:.2f}/uçuş), pitbull %{tot_pit/max(tot_shots,1)*100:.0f}, "
        f"vuruş %{tot_hit/max(tot_shots,1)*100:.0f} | ort. süre {avg_s:.0f} s",
        "",
        f"{'#':>2}  {'NM':>5}  {'sonuç':<9} {'süre':>5}  {'M':>2} {'K':>2}  {'pit':>3} {'vur':>3}  kırmızı",
        "-" * 78,
    ]
    for r in results:
        lines.append(f"{r['index']:>2}  {r['start_range_nm']:>5.1f}  {r['outcome']:<9} {r['time_s']:>5.0f}  "
                     f"{r['shots']:>2} {r['red_shots']:>2}  {r['pitbull']:>3} {r['hits']:>3}  {r['enemy']}")

    report = "\n".join(lines) + "\n"
    (out_dir / "ozet.txt").write_text(report, encoding="utf-8")
    with (out_dir / "degerlendirme.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(results)
    meta = {
        "model_path": model_path,
        "model_tag": model_tag,
        "mode": args.mode,
        "stage": args.stage,
        "red": args.red or "varsayılan",
        "total_flights": total,
        "elapsed_s": round(elapsed, 1),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = write_eval_html(out_dir)

    print(report)
    print(f"HTML rapor : {html_path}")
    print(f"Kayıtlar   : {out_dir}")


if __name__ == "__main__":
    main()
