# BVR-RL Kod Haritası (Ödül, MLP/PPO, Girdi ve Çıktı)

`projects/bvr-rl/otopilot_agent/` içindeki RL hattının tamamı 6 ana dosyada toplanıyor. Tüm girdi (80 sayı), çıktı (`9×3×2`), ödül ve müfredat tablolarının tek tek açıklaması için bkz. [`otopilot_agent/AJAN_REFERANS.md`](otopilot_agent/AJAN_REFERANS.md).

---

## 1. Ödül Ayarlamaları (Sayılar ve Hesap)

- **Katsayılar (değerleri değiştireceğin yer):** [`otopilot_agent/common.yaml`](otopilot_agent/common.yaml) (`reward:` bloğu — `enemy_down: 5.0`, `hit: -5.0`, `no_kill: -1.0`, `launch`, `datalink`, `pitbull`, `miss_refund`, `retreat`, `maneuver_switch`, `low_energy`…).
- **Formüller ve iade defteri (`MissileLedger`):** [`otopilot_agent/env/reward.py`](otopilot_agent/env/reward.py)
  - `event_reward`: vurma / vurulma / ıska / pitbull / datalink kopması
  - `launch_reward`: atış + atış açısı (ATA)
  - `step_reward`: vuramama / uzaklaşma / pasiflik / dönüş-itki değişimi / düşük enerji
  - `MissileLedger.step`: datalink tavanı + kademeli ıska iadesi
- **Her adımda toplanıp PPO'ya döndürüldüğü yer:** [`otopilot_agent/env/combat_env.py`](otopilot_agent/env/combat_env.py) (`CombatEnv.step_reward()`).
- **Yeni ödül parametresi eklemek için:** `common.yaml` + [`otopilot_agent/settings.py`](otopilot_agent/settings.py) (`RewardSettings`) + `env/reward.py`.

---

## 2. MLP Mimarisi ve PPO Kurulumu

- **MLP katman boyutları (`[256, 256]`):** [`otopilot_agent/common.yaml`](otopilot_agent/common.yaml) (`net_arch: [256, 256]`) → hem aktör (`pi`) hem kritik (`vf`) ağı buradan kurulur.
- **PPO hiperparametreleri (`learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `ent_coef`, `gamma`, `throttle/fire_entropy_scale`):**
  - Ortak varsayılanlar: [`otopilot_agent/common.yaml`](otopilot_agent/common.yaml) (`training_defaults:`)
  - Aşama bazlı ezme: `otopilot_agent/stages/<aşama>/train.yaml` (ör. [`7_normal_dusman_genel/train.yaml`](otopilot_agent/stages/7_normal_dusman_genel/train.yaml))
- **PPO nesnesinin yaratıldığı ve eğitildiği yer:** [`otopilot_agent/training/train.py`](otopilot_agent/training/train.py)
  - `create_model()`: `PPO(MaskedActorCriticPolicy, ...)`, başlangıç ateş ve askeri gaz bias'ı
  - `train_stage()`: `model.learn(...)` döngüsü
- **Özel politika & tetik maskesi (3 kafalı entropi ağırlığı + tetik kilitliyken `P(at) = 0`):** [`otopilot_agent/training/policy.py`](otopilot_agent/training/policy.py) (`MaskedActorCriticPolicy`).

---

## 3. Girdi (Gözlem) Nereden Üretilip Ağa Veriliyor?

- **80 sayılık gözlem vektörünün tanımı:** [`otopilot_agent/env/observation.py`](otopilot_agent/env/observation.py) (`build_observation`, `bvr-gozlem-3`: kendim `14` + düşman `14` + 2 düşman füzesi `20` + sayılar `4` + 2 kendi füzem `16` + son dönüş `9` + son itki `3` = **80**). İndeks bazlı tam liste ve ölçekler: [`AJAN_REFERANS.md` §1](otopilot_agent/AJAN_REFERANS.md#1-girdiler-observation-space--80-say%C4%B1-bvr-gozlem-3).
- **Eğitimde ağa verildiği yer:** [`otopilot_agent/env/combat_env.py`](otopilot_agent/env/combat_env.py) (`CombatEnv.observation()`), `reset()` ve `step()` dönüşünde SB3 PPO'ya gider.
- **Sim'de / self-play'de donmuş modele verildiği yer:** [`otopilot_agent/agent_pilots.py`](otopilot_agent/agent_pilots.py) (`ModelPilot.decide()`).

---

## 4. Çıktı (Eylem) Nereden Alınıp Uçağa Uygulanıyor?

- **3 kafalı çıkış tanımı (`[dönüş 0..8, itki 0..2, ateş 0..1]`):** [`otopilot_agent/env/actions.py`](otopilot_agent/env/actions.py) (`ACTION_NVEC = [9, 3, 2]`, `build_actions()`). Tablo ve kurallar: [`AJAN_REFERANS.md` §2](otopilot_agent/AJAN_REFERANS.md#2-%C3%A7%C4%B1kt%C4%B1lar-action-space--multidiscrete9-3-2).
- **Gymnasium uzayları (`action_space` / `observation_space`):** [`otopilot_agent/env/combat_env.py`](otopilot_agent/env/combat_env.py) (`CombatEnv.__init__`).
- **PPO'nun seçtiği `[dönüş, itki, ateş]` eyleminin sim'e aktarılışı:**
  1. [`otopilot_agent/env/combat_env.py`](otopilot_agent/env/combat_env.py): `step(action)` → `apply_action()` → `blue_pilot.select(...)` → `fly_decision_interval()` (24 tick = 2 s uçar)
  2. [`otopilot_agent/agent_pilots.py`](otopilot_agent/agent_pilots.py): `AgentPilot.select()` ve `decide()` → `TurnStep` manevrasına gaz + G + ateş emri verip `PilotDecision` olarak simülatöre iletir.

---

## Özet Akış

```text
run.py → train.py (PPO + MLP [256, 256]) → policy.py (tetik maskesi) → combat_env.py (reset / step)
  ├─ Girdi : Picture → observation.py (80 float) → PPO
  ├─ Çıktı : PPO → actions.py [dönüş, itki, ateş] → agent_pilots.py → EpisodeRunner (bvr-sim, 2 s)
  └─ Ödül  : common.yaml + reward.py → combat_env.step_reward() → PPO
```
