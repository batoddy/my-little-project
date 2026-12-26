"""Seçenek B — Model Açıklanabilirliği (Explainability):
Verilen model (best_model.zip / havuz modeli) üzerinde kısa bir sınav (varsayılan 8 uçuş) koşarak:
  1. Eylem Bazlı Input → Output Isı Haritası: Her çıktı (en sık 8 eylem + ateş) için hangi girdi gruplarına
     ve hangi 3 tekil girdiye en çok baktığı (|gradyan × girdi|).
  2. Durum → Çıktı Haritası: Gelen füze var/yok, menzil bölgesi (<NEZ / NEZ-DOR / DOR-WEZ / >WEZ),
     irtifa (<20k / 20-30k / >30k ft) ve Kırmızı Winchester durumlarında en çok hangi çıktıyı verdiği."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import workspace_root

INPUT_GROUPS = ("kendim", "düşman uçak", "düşman füzeleri", "füze sayıları", "kendi füzelerim", "son eylem", "son itki")

# observation.py (bvr-gozlem-3, 80 girdi) sabit indeksleri
ALT_IDX = 0                  # alt_ft / 40000
CAN_FIRE_IDX = 10            # 0/1
ENEMY_SEEN_IDX = 14          # 0/1
RNG_RMAX_IDX = 24            # menzil / Rmax'ım (≤ 1.0: WEZ içinde)
RNG_NEZ_IDX = 25             # menzil / NEZ'im
THREAT1_EXISTS_IDX = 28      # 0/1
ENEMY_FIRED_IDX = 49         # düşmanın attığı / 6


def _ensure_project_paths():
    root = workspace_root()
    for rel in ("src", "projects/bvr-rl"):
        p = str((root / rel).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


def _select_model_for_explain(exp_data):
    """Analiz için en anlamlı aşamayı ve modeli seçer (öncelik 7. aşama best_model, yoksa son aşama)."""
    stages = exp_data["stages"]
    # Öncelik: 7_normal_dusman_genel (sabit doktrinli rakipte en temiz explainability), yoksa son aşama
    if "7_normal_dusman_genel" in stages:
        st_name = "7_normal_dusman_genel"
    else:
        st_name = list(stages.keys())[-1]
    st_dir = stages[st_name]["dir"]
    model_zip = st_dir / "modeller" / "best_model.zip"
    if not model_zip.exists():
        model_zip = st_dir / "modeller" / "final_model.zip"
    return st_name, model_zip


def run_explainability(exp_data, stage_name=None, model_path=None, n_flights=8, seed_base=7000):
    """Kısa sınav koşup (heatmap_rows, state_rows, meta) döndürür. Hata/uyumsuzlukta (None, None, reason)."""
    if stage_name is None or model_path is None:
        stage_name, model_path = _select_model_for_explain(exp_data)
    model_path = Path(model_path)
    if not model_path.exists():
        return None, None, f"Model dosyası bulunamadı: {model_path}"

    try:
        _ensure_project_paths()
        from stable_baselines3 import PPO
        from otopilot_agent.env import actions as actions_mod
        from otopilot_agent.env.combat_env import CombatEnv
        from otopilot_agent.env.observation import observation_feature_names
        from otopilot_agent.settings import load_common
        from otopilot_agent.training.monitor import ExamFlight
    except Exception as exc:
        return None, None, f"Ortam/SB3 yüklenemedi: {exc}"

    try:
        model = PPO.load(model_path, device="cpu")
    except Exception as exc:
        return None, None, f"Model yüklenemedi: {exc}"

    # Modelin eylem sayısını ortamınkiyle doğrula
    n_actions_model = int(model.action_space.nvec[0])
    common = load_common()
    # Eğer common.yaml farklı action_set'e ayarlıysa uyar
    if n_actions_model != len(actions_mod.ACTION_NAMES):
        return (None, None,
                f"Model {n_actions_model} eylemli ({exp_data['action_set']}), aktif common.yaml ise "
                f"{len(actions_mod.ACTION_NAMES)} eylemli ({common.action_set}). "
                f"Açıklanabilirlik için common.yaml action_set eşleşmeli.")

    action_names = list(actions_mod.ACTION_NAMES)
    throttle_names = list(actions_mod.THROTTLE_NAMES) if len(model.action_space.nvec) == 3 else []
    feature_names = observation_feature_names(action_names, throttle_names)
    n_features = len(feature_names)
    if int(model.observation_space.shape[0]) != n_features:
        return None, None, f"Gözlem boyu uyumsuz (model {model.observation_space.shape[0]} vs {n_features})."

    # Grup indeksleri
    group_indices = {g: [i for i, (grp, _) in enumerate(feature_names) if grp == g] for g in INPUT_GROUPS}

    env = CombatEnv(common=common, stage_name=stage_name)
    policy = model.policy

    # Toplayıcılar
    action_grad_sums = defaultdict(lambda: np.zeros(n_features, dtype=np.float64))
    action_counts = Counter()
    fire_grad_sum = np.zeros(n_features, dtype=np.float64)
    fire_grad_count = 0

    # Durum -> Çıktı toplayıcıları: bucket_name -> {action_counts, fire_probs, count}
    state_buckets = defaultdict(lambda: {"actions": Counter(), "fire_probs": [], "count": 0})

    try:
        for fi in range(n_flights):
            flight = ExamFlight(stage_name, fi, n_flights, None, False, seed_base)
            env.set_exam_flight(flight)
            obs, _ = env.reset()
            done = False
            while not done:
                obs_batch = np.asarray(obs, dtype=np.float32)[None, :]
                obs_t = policy.obs_to_tensor(obs_batch)[0].detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    heads = policy.get_distribution(obs_t).distribution
                    if len(heads) == 3:
                        man_dist, throt_dist, fire_dist = heads
                        chosen_throt = int(throt_dist.probs.argmax(dim=1).item())
                    else:
                        man_dist, fire_dist = heads
                        chosen_throt = None
                    man_probs = man_dist.probs
                    chosen_act = int(man_probs.argmax(dim=1).item())
                    fire_prob = float(fire_dist.probs[0, actions_mod.FIRE_INDEX].item())
                    can_fire = bool(obs[CAN_FIRE_IDX] > 0.5)

                    # Manevra gradyan × girdi
                    man_out = man_dist.log_prob(torch.tensor([chosen_act]))
                    g_man = torch.autograd.grad(man_out.sum(), obs_t, retain_graph=can_fire)[0]
                    attr_man = (g_man * obs_t).abs().detach()[0].cpu().numpy()
                    s_man = attr_man.sum()
                    if s_man > 1e-12:
                        action_grad_sums[chosen_act] += attr_man / s_man
                        action_counts[chosen_act] += 1

                    # Ateş gradyan × girdi (yalnız tetik açıkken)
                    if can_fire:
                        fire_out = fire_dist.logits[0, actions_mod.FIRE_INDEX] - fire_dist.logits[0, 0]
                        g_fire = torch.autograd.grad(fire_out, obs_t, retain_graph=False)[0]
                        attr_fire = (g_fire * obs_t).abs().detach()[0].cpu().numpy()
                        s_fire = attr_fire.sum()
                        if s_fire > 1e-12:
                            fire_grad_sum += attr_fire / s_fire
                            fire_grad_count += 1

                # Durum kovalarını güncelle
                act_name = action_names[chosen_act]
                buckets = []
                # 1. Gelen füze
                buckets.append(("Gelen füze", "Füze VAR (savunma)" if obs[THREAT1_EXISTS_IDX] > 0.5 else "Füze YOK (serbest)"))
                # 2. Menzil bölgesi
                if obs[ENEMY_SEEN_IDX] > 0.5:
                    if obs[RNG_NEZ_IDX] <= 1.0:
                        buckets.append(("Menzil bölgesi", "< NEZ (yakın / kesin bölge)"))
                    elif obs[RNG_RMAX_IDX] <= 0.70:
                        buckets.append(("Menzil bölgesi", "NEZ – 0.7 Rmax (orta BVR)"))
                    elif obs[RNG_RMAX_IDX] <= 1.0:
                        buckets.append(("Menzil bölgesi", "0.7 – 1.0 Rmax (uzak WEZ)"))
                    else:
                        buckets.append(("Menzil bölgesi", "> WEZ (menzil dışı)"))
                # 3. İrtifa
                alt_ft = float(obs[ALT_IDX]) * 40000.0
                if alt_ft < 20000:
                    buckets.append(("İrtifa", "Alçak (< 20k ft)"))
                elif alt_ft <= 30000:
                    buckets.append(("İrtifa", "Orta (20k – 30k ft)"))
                else:
                    buckets.append(("İrtifa", "Yüksek (> 30k ft)"))
                # 4. Kırmızı mühimmat
                enemy_fired = round(float(obs[ENEMY_FIRED_IDX]) * 6.0)
                buckets.append(("Kırmızı mühimmat", "Winchester (≥4 attı)" if enemy_fired >= 4 else "Füzesi var (<4 attı)"))

                for grp, lbl in buckets:
                    b = state_buckets[(grp, lbl)]
                    b["actions"][act_name] += 1
                    b["count"] += 1
                    if can_fire:
                        b["fire_probs"].append(fire_prob)

                fire_cmd = 1 if (can_fire and fire_prob > 0.5) else 0
                step_act = ([chosen_act, chosen_throt, fire_cmd] if chosen_throt is not None
                            else [chosen_act, fire_cmd])
                obs, _, terminated, truncated, _ = env.step(np.array(step_act, dtype=np.int64))
                done = bool(terminated or truncated)
    finally:
        env.close()

    # 1. Heatmap satırları: en sık 8 eylem + ATEŞ
    total_decisions = sum(action_counts.values()) or 1
    heatmap_rows = []
    for act_idx, cnt in action_counts.most_common(8):
        avg_shares = action_grad_sums[act_idx] / cnt
        grp_vals = [float(avg_shares[group_indices[g]].sum()) for g in INPUT_GROUPS]
        top3 = np.argsort(avg_shares)[::-1][:3]
        top3_txt = ", ".join(f"{feature_names[i][1]} %{avg_shares[i]*100:.0f}" for i in top3)
        heatmap_rows.append((action_names[act_idx], f"(%{cnt/total_decisions*100:.0f}, n={cnt})", grp_vals, top3_txt))

    if fire_grad_count > 0:
        avg_f = fire_grad_sum / fire_grad_count
        grp_vals = [float(avg_f[group_indices[g]].sum()) for g in INPUT_GROUPS]
        top3 = np.argsort(avg_f)[::-1][:3]
        top3_txt = ", ".join(f"{feature_names[i][1]} %{avg_f[i]*100:.0f}" for i in top3)
        heatmap_rows.append(("ATEŞ KARARI", f"(tetik açık, n={fire_grad_count})", grp_vals, top3_txt))

    # 2. Durum -> Çıktı satırları (sıralı ve sade)
    desired_order = [
        ("Gelen füze", "Füze VAR (savunma)"),
        ("Gelen füze", "Füze YOK (serbest)"),
        ("Menzil bölgesi", "> WEZ (menzil dışı)"),
        ("Menzil bölgesi", "DOR – WEZ (uzak atış)"),
        ("Menzil bölgesi", "NEZ – DOR (orta BVR)"),
        ("Menzil bölgesi", "< NEZ (yakın / kesin bölge)"),
        ("İrtifa", "Alçak (< 20k ft)"),
        ("İrtifa", "Orta (20k – 30k ft)"),
        ("İrtifa", "Yüksek (> 30k ft)"),
        ("Kırmızı mühimmat", "Füzesi var (<4 attı)"),
        ("Kırmızı mühimmat", "Winchester (≥4 attı)"),
    ]
    state_rows = []
    for key in desired_order:
        if key not in state_buckets or state_buckets[key]["count"] == 0:
            continue
        b = state_buckets[key]
        cnt = b["count"]
        top3_acts = ", ".join(f"{a} %{c/cnt*100:.0f}" for a, c in b["actions"].most_common(3))
        p_fire = (sum(b["fire_probs"]) / len(b["fire_probs"])) if b["fire_probs"] else None
        state_rows.append({
            "group": key[0], "state": key[1], "count": cnt,
            "top_actions": top3_acts, "fire_prob": p_fire,
        })

    meta = {
        "stage": stage_name, "model_name": model_path.name,
        "n_flights": n_flights, "total_decisions": total_decisions,
    }
    return heatmap_rows, state_rows, meta
