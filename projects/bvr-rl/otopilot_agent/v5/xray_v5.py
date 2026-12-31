r"""ajan_v5 Sinir Agi Rontgeni & Karar Dinamikleri Analizcisi.

Iki katmanli olcum yapar (simulasyon gerektirmeden ~2-3 sn/model):
  1. Karar Dinamikleri (on-policy ucus gozlemleri veya yedek referans seti):
     - 4 kafa icin (manevra, itki, ates, beklenti V(s)) gradyan x girdi onem paylari (grup + ilk 10 tekil girdi)
     - Ates ozguveni & menzil/geometri profili (uzak/orta/yakin/NEZ, iyi vs kotu geometri, P90 ozguven)
     - Tehdit refleksi (tehdit yokken vs varken sert 3g/4g donus orani) ve 8 taktik faz davranis tablosu
  2. Ag Sagligi & BC Farklilasma (sabit 1500 referans savas aninda elma-elma kiyas):
     - 3 kafa entropisi, BC'ye gore KL iraksamasi ve farkli donus orani (%)
     - Kritik agi V(s) tehdit kalibrasyonu, aktivasyon sagligi ve agirlik L2 normlari

Geriye donuk doldurma kullanimi:
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\xray_v5.py --run-dir ajanlar\ajan_v5\v5.3
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from otopilot_agent.env.actions import ACTION_NAMES, THROTTLE_NAMES
from otopilot_agent.env.observation import (
    CAN_FIRE_INDEX,
    ENEMY_MISSILE_SIZE,
    ENEMY_MISSILE_SLOTS,
    ENEMY_MISSILE_START,
    OWN_MISSILE_SIZE,
    OWN_MISSILE_SLOTS,
    OWN_MISSILE_START,
    observation_feature_names,
)
from otopilot_agent.training.insight import decision_insights

DEFAULT_REF_DATA = Path("ajanlar/ajan_v5/bc_data/main_standart_skate.npz")
DEFAULT_BC_MODEL = Path("ajanlar/ajan_v5/models/bc_init.zip")

IDX_ENEMY_ATA_SIN = 17
IDX_ENEMY_ATA_COS = 18
IDX_RANGE_RMAX = 24
IDX_RANGE_NEZ = 25
IDX_OWN_READY = 81
IDX_ENEMY_MISSILES_AIR = 83
IDX_OWN_MISSILES_AIR = 84

HARD_TURN_INDICES = (0, 1, 7, 8)
STRAIGHT_INDEX = 4


def _build_phase_masks(obs_arr: np.ndarray) -> dict[str, np.ndarray]:
    """8 gercek BVR taktik fazi icin boolean maskeler (sifir ek simulasyon)."""
    has_threat = obs_arr[:, IDX_ENEMY_MISSILES_AIR] > 0.01
    pit_cols = [ENEMY_MISSILE_START + s * ENEMY_MISSILE_SIZE + (ENEMY_MISSILE_SIZE - 1) for s in range(ENEMY_MISSILE_SLOTS)]
    enemy_pitbull = np.any(obs_arr[:, pit_cols] > 0.5, axis=1)

    own_dl_mask = np.zeros(len(obs_arr), dtype=bool)
    for s in range(OWN_MISSILE_SLOTS):
        base = OWN_MISSILE_START + s * OWN_MISSILE_SIZE
        own_dl_mask |= (obs_arr[:, base] > 0.5) & (obs_arr[:, base + 3] < 0.5)

    can_fire = obs_arr[:, CAN_FIRE_INDEX] > 0.5
    close_rng = obs_arr[:, IDX_RANGE_RMAX] < 0.65
    winchester = (obs_arr[:, IDX_OWN_READY] < 0.01) & (obs_arr[:, IDX_OWN_MISSILES_AIR] < 0.01)
    return {
        "tumu": np.ones(len(obs_arr), dtype=bool),
        "yaklasma": ~has_threat,
        "atis_firsati": can_fire,
        "crank_destek": own_dl_mask,
        "yakin_nez": close_rng,
        "fuze_oncesi": has_threat & ~enemy_pitbull,
        "pitbull": has_threat & enemy_pitbull,
        "muhimmat_bitti": winchester,
    }


@functools.lru_cache(maxsize=2)
def _load_ref_states(ref_data_str: str, n_samples: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    p = Path(ref_data_str)
    if not p.is_file():
        return np.zeros((0, 129), dtype=np.float32), np.zeros((0,), dtype=bool)
    loaded = np.load(p, allow_pickle=False)
    obs_all, cf_all = loaded["obs"], loaded["can_fire"]
    idx = np.random.default_rng(42).choice(len(obs_all), size=min(n_samples, len(obs_all)), replace=False)
    return obs_all[idx].astype(np.float32), cf_all[idx].astype(bool)


@functools.lru_cache(maxsize=2)
def _load_bc_ref_policy(bc_model_str: str):
    p = Path(bc_model_str)
    if not p.is_file():
        return None
    m = PPO.load(str(p), device="cpu")
    m.policy.eval()
    return m.policy


def _safe_mean_pct(arr: np.ndarray, mask: np.ndarray) -> float | None:
    return round(float(100.0 * arr[mask].mean()), 1) if np.any(mask) else None


def _l2_norm(module: torch.nn.Module) -> float:
    sq = sum(float(p.detach().pow(2).sum().item()) for p in module.parameters())
    return round(math.sqrt(max(0.0, sq)), 2)


def _compute_fire_and_phase(policy, dyn_obs: np.ndarray, dyn_cf: np.ndarray, dev) -> tuple[dict, dict, dict]:
    dyn_t = torch.from_numpy(dyn_obs).to(dev)
    with torch.no_grad():
        d_turn_d, _, d_fire_d = policy.get_distribution(dyn_t).distribution
        p_fire = d_fire_d.probs[:, 1].detach().cpu().numpy()
        turn_argmax = d_turn_d.probs.argmax(dim=1).detach().cpu().numpy()
        dyn_vals = policy.predict_values(dyn_t).squeeze(-1).detach().cpu().numpy()

    rmax = dyn_obs[:, IDX_RANGE_RMAX]
    nez = dyn_obs[:, IDX_RANGE_NEZ]
    ata_deg = np.degrees(np.abs(np.arctan2(dyn_obs[:, IDX_ENEMY_ATA_SIN], dyn_obs[:, IDX_ENEMY_ATA_COS])))
    has_threat = dyn_obs[:, IDX_ENEMY_MISSILES_AIR] > 0.01

    unlocked_pf = p_fire[dyn_cf]
    fire_profile = {
        "unlocked_count": int(dyn_cf.sum()),
        "p_fire_mean": round(float(100.0 * unlocked_pf.mean()), 1) if len(unlocked_pf) else 0.0,
        "p_fire_p90": round(float(100.0 * np.percentile(unlocked_pf, 90)), 1) if len(unlocked_pf) else 0.0,
        "p_fire_far": _safe_mean_pct(p_fire, dyn_cf & (rmax > 0.85)),
        "p_fire_mid": _safe_mean_pct(p_fire, dyn_cf & (rmax >= 0.60) & (rmax <= 0.85)),
        "p_fire_close": _safe_mean_pct(p_fire, dyn_cf & (rmax < 0.60)),
        "p_fire_nez": _safe_mean_pct(p_fire, dyn_cf & (nez <= 1.0)),
        "p_fire_good_geom": _safe_mean_pct(p_fire, dyn_cf & (ata_deg <= 15.0) & (rmax <= 0.75)),
        "p_fire_bad_geom": _safe_mean_pct(p_fire, dyn_cf & ((ata_deg > 20.0) | (rmax > 0.85))),
    }

    is_hard_turn = np.isin(turn_argmax, HARD_TURN_INDICES)
    is_straight = turn_argmax == STRAIGHT_INDEX
    threat_reflex = {
        "hard_turn_no_threat_pct": _safe_mean_pct(is_hard_turn.astype(np.float32), ~has_threat),
        "hard_turn_with_threat_pct": _safe_mean_pct(is_hard_turn.astype(np.float32), has_threat),
    }

    phase_behavior = {}
    for pk, pm in _build_phase_masks(dyn_obs).items():
        cnt = int(pm.sum())
        if cnt == 0:
            continue
        ul_pm = pm & dyn_cf
        phase_behavior[pk] = {
            "n": cnt,
            "straight_pct": round(float(100.0 * is_straight[pm].mean()), 1),
            "hard_turn_pct": round(float(100.0 * is_hard_turn[pm].mean()), 1),
            "soft_turn_pct": round(float(100.0 * (~is_straight[pm] & ~is_hard_turn[pm]).mean()), 1),
            "p_fire_pct": round(float(100.0 * p_fire[ul_pm].mean()), 1) if np.any(ul_pm) else None,
            "v_mean": round(float(dyn_vals[pm].mean()), 3),
        }
    return fire_profile, threat_reflex, phase_behavior


def _compute_input_importance(model: PPO, dyn_obs: np.ndarray, insight_samples: int) -> dict:
    n_ins = min(insight_samples, len(dyn_obs))
    ins_obs = dyn_obs[:: max(1, len(dyn_obs) // n_ins)][:n_ins]
    ins = decision_insights(model, ins_obs)
    feat_names = observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
    phase_masks = _build_phase_masks(ins_obs)

    def _pack(vec: np.ndarray) -> dict:
        g_sum: dict[str, float] = {}
        for (g, _), v in zip(feat_names, vec):
            g_sum[g] = g_sum.get(g, 0.0) + float(v)
        all_items = sorted(
            (
                {"group": g, "name": n, "feature": f"{g}: {n}", "pct": round(float(v) * 100.0, 2)}
                for (g, n), v in zip(feat_names, vec)
            ),
            key=lambda x: -x["pct"],
        )
        return {
            "groups": {k: round(v * 100.0, 1) for k, v in sorted(g_sum.items(), key=lambda kv: -kv[1])},
            "all": all_items,
            "top10": all_items[:10],
        }

    input_importance = {}
    for head in ("manevra", "itki", "ateş", "beklenti"):
        arr = ins["importance"][head]
        base_mask = (ins_obs[:, CAN_FIRE_INDEX] > 0.5) if head == "ateş" else np.ones(len(ins_obs), dtype=bool)
        if not np.any(base_mask):
            base_mask = np.ones(len(ins_obs), dtype=bool)
        tumu = _pack(arr[base_mask].mean(axis=0))
        by_phase = {}
        for pk, pmask in phase_masks.items():
            m = base_mask & pmask
            if np.any(m):
                p_pack = _pack(arr[m].mean(axis=0))
                p_pack["n"] = int(m.sum())
                by_phase[pk] = p_pack
        tumu["by_phase"] = by_phase
        input_importance[head] = tumu
    return input_importance


def _compute_bc_drift(dists_cur, eval_obs: np.ndarray, eval_cf: np.ndarray, has_threat: np.ndarray, bc_model_path: str | Path) -> dict:
    bc_pol = _load_bc_ref_policy(str(Path(bc_model_path).resolve()))
    if bc_pol is None:
        return {}
    with torch.no_grad():
        d_bc = bc_pol.get_distribution(torch.from_numpy(eval_obs)).distribution
        d_cur_cpu = [torch.distributions.Categorical(probs=d.probs.detach().cpu()) for d in dists_cur]
        kl_turn = float(torch.distributions.kl_divergence(d_cur_cpu[0], d_bc[0]).mean().item())
        kl_thr = float(torch.distributions.kl_divergence(d_cur_cpu[1], d_bc[1]).mean().item())
        kl_fire = float(torch.distributions.kl_divergence(d_cur_cpu[2], d_bc[2])[eval_cf].mean().item()) if np.any(eval_cf) else 0.0
        bc_arg = d_bc[0].probs.argmax(dim=1).numpy()
        cur_arg = d_cur_cpu[0].probs.argmax(dim=1).numpy()
        diff_no = float(100.0 * (cur_arg[~has_threat] != bc_arg[~has_threat]).mean()) if np.any(~has_threat) else 0.0
        diff_yes = float(100.0 * (cur_arg[has_threat] != bc_arg[has_threat]).mean()) if np.any(has_threat) else 0.0
    return {
        "kl_turn": round(kl_turn, 3),
        "kl_throttle": round(kl_thr, 3),
        "kl_fire": round(kl_fire, 3),
        "diff_turn_no_threat_pct": round(diff_no, 1),
        "diff_turn_with_threat_pct": round(diff_yes, 1),
    }


def _compute_health_and_calibration(policy, eval_obs: np.ndarray, eval_cf: np.ndarray, dev, bc_model_path: str | Path) -> tuple[dict, dict, dict, dict]:
    eval_t = torch.from_numpy(eval_obs).to(dev)
    has_threat = eval_obs[:, IDX_ENEMY_MISSILES_AIR] > 0.01
    with torch.no_grad():
        d_turn, d_thr, d_fire = policy.get_distribution(eval_t).distribution
        entropy = {
            "turn": round(float(d_turn.entropy().mean().item()), 3),
            "throttle": round(float(d_thr.entropy().mean().item()), 3),
            "fire": round(float(d_fire.entropy()[eval_cf].mean().item()), 3) if np.any(eval_cf) else 0.0,
        }
        vals = policy.predict_values(eval_t).squeeze(-1).detach().cpu().numpy()
        v_no = float(vals[~has_threat].mean()) if np.any(~has_threat) else 0.0
        v_yes = float(vals[has_threat].mean()) if np.any(has_threat) else 0.0
        value_cal = {
            "v_no_threat": round(v_no, 3),
            "v_with_threat": round(v_yes, 3),
            "v_diff": round(v_yes - v_no, 3),
            "v_std": round(float(vals.std()), 3),
        }
        pi_feat = policy.pi_features_extractor(eval_t) if not policy.share_features_extractor else policy.features_extractor(eval_t)
        h_pi = policy.mlp_extractor.policy_net(pi_feat)
        act_name = getattr(policy, "activation_fn", torch.nn.SiLU).__name__
        neuron_health = {
            "activation": act_name,
            "tanh_sat_pct": round(float(100.0 * (h_pi.abs() > 0.98).float().mean().item()), 1) if act_name == "Tanh" else None,
            "dead_pct": round(float(100.0 * (h_pi.abs() < 0.01).float().mean().item()), 1),
            "actor_weight_norm": _l2_norm(policy.mlp_extractor.policy_net),
            "critic_weight_norm": _l2_norm(policy.mlp_extractor.value_net),
        }
        bc_drift = _compute_bc_drift((d_turn, d_thr, d_fire), eval_obs, eval_cf, has_threat, bc_model_path)
    return entropy, bc_drift, value_cal, neuron_health


def compute_model_xray(
    model_or_path: PPO | str | Path,
    *,
    on_policy_obs: np.ndarray | None = None,
    bc_model_path: str | Path = DEFAULT_BC_MODEL,
    ref_data_path: str | Path = DEFAULT_REF_DATA,
    insight_samples: int = 256,
) -> dict:
    """Tek bir PPO modeli icin kapsamli karar dinamikleri + ag sagligi rontgeni."""
    model = model_or_path if isinstance(model_or_path, PPO) else PPO.load(str(model_or_path), device="cpu")
    policy = model.policy
    policy.eval()
    dev = next(policy.parameters()).device

    ref_obs, ref_cf = _load_ref_states(str(Path(ref_data_path).resolve()))
    use_on_policy = on_policy_obs is not None and len(on_policy_obs) >= 64
    dyn_obs = np.asarray(on_policy_obs, dtype=np.float32) if use_on_policy else ref_obs
    if len(dyn_obs) == 0:
        return {}
    dyn_cf = (dyn_obs[:, CAN_FIRE_INDEX] > 0.5) if use_on_policy else ref_cf

    fire_profile, threat_reflex, phase_behavior = _compute_fire_and_phase(policy, dyn_obs, dyn_cf, dev)
    input_importance = _compute_input_importance(model, dyn_obs, insight_samples)

    eval_obs = ref_obs if len(ref_obs) > 0 else dyn_obs
    eval_cf = ref_cf if len(ref_obs) > 0 else dyn_cf
    entropy, bc_drift, value_cal, neuron_health = _compute_health_and_calibration(policy, eval_obs, eval_cf, dev, bc_model_path)

    return {
        "obs_source": "on_policy" if use_on_policy else "ref_bc",
        "obs_count": int(len(dyn_obs)),
        "fire_profile": fire_profile,
        "threat_reflex": threat_reflex,
        "phase_behavior": phase_behavior,
        "input_importance": input_importance,
        "entropy": entropy,
        "bc_drift": bc_drift,
        "value_calibration": value_cal,
        "neuron_health": neuron_health,
    }


def backfill_run_xrays(
    run_dir: Path,
    *,
    bc_model_path: Path = DEFAULT_BC_MODEL,
    ref_data_path: Path = DEFAULT_REF_DATA,
    include_bc_karne: bool = True,
) -> int:
    """Mevcut karne.json dosyalarina 'xray' blogunu geriye donuk ekler."""
    torch.set_num_threads(1)
    targets: list[tuple[Path, Path]] = []
    if include_bc_karne:
        bc_karne = run_dir.parent.parent / "models" / "bc_baslangic_karne.json"
        if bc_karne.is_file() and bc_model_path.is_file():
            targets.append((bc_model_path, bc_karne))

    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.is_dir():
        for kp in sorted(ckpt_dir.glob("*.karne.json")):
            zp = kp.with_name(kp.name.replace(".karne.json", ".zip"))
            if zp.is_file():
                targets.append((zp, kp))

    final_zip, final_karne = run_dir / "ajan_v5_final.zip", run_dir / "final_karne.json"
    if final_zip.is_file() and final_karne.is_file():
        targets.append((final_zip, final_karne))

    for zp, kp in targets:
        d = json.loads(kp.read_text(encoding="utf-8"))
        d["xray"] = compute_model_xray(zp, bc_model_path=bc_model_path, ref_data_path=ref_data_path)
        kp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [X-Ray] {zp.name} -> {kp.name}", flush=True)
    return len(targets)


def main():
    parser = argparse.ArgumentParser(description="ajan_v5 mevcut karne.json dosyalarina ag rontgeni (xray) ekler.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bc-model", type=Path, default=DEFAULT_BC_MODEL)
    parser.add_argument("--ref-data", type=Path, default=DEFAULT_REF_DATA)
    args = parser.parse_args()
    n = backfill_run_xrays(args.run_dir, bc_model_path=args.bc_model, ref_data_path=args.ref_data)
    print(f"Toplam {n} karne rontgenle guncellendi.")


if __name__ == "__main__":
    main()
