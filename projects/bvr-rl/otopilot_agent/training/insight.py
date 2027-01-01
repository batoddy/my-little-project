"""Ajanın "düşünce yapısı": ağın bir gözlemde ne istediği ve neye baktığı. Yalnız sınavda hesaplanır, eğitime dokunmaz.

Her karar için:
  olasılıklar : 10 manevranın olasılığı ve P(at) (eylemin iki parçası)
  beklenti    : değer ağının tahmini V(s): "bu durumdan sonra toplam ne kadar ödül alacağım"
  önem        : kararın her girdiye duyarlılığı, gradyan × girdi (|∂çıktı/∂girdi · girdi|), karar başına %100'e oranlanır.
                Üç çıktı için ayrı: manevra (seçilen manevranın log olasılığı), ateş (log P(at) − log P(atma)),
                beklenti (V). Sıfır olan girdinin (ör. boş füze yuvası) önemi 0'dır: kararı o an etkilemiyordur.
İlk katmanın ağırlıklarına bakmak yanıltır (ağ doğrusal değil, girdilerin ölçekleri farklı); bu yüzden gradyan × girdi."""
import collections

import numpy as np
import torch

from bvr_pilots.controller import DECISION_CHANNELS, decision_annotations
from otopilot_agent.env.actions import ACTION_NAMES, FIRE_INDEX, THROTTLE_NAMES
from otopilot_agent.env.observation import observation_feature_names
from otopilot_agent.env.reward import REWARD_PARTS

HEADS = ("manevra", "itki", "ateş", "beklenti")
TOP_INPUT_COUNT = 3                  # kayıtta karar başına yazılan en etkili girdi sayısı
TOP_FEATURE_COUNT = 10               # raporda gösterilen en etkili girdi sayısı

MANEUVER_PROBABILITY_PREFIX = "agent_prob_"
MANEUVER_PROBABILITY_KEY = "agent_prob"
THROTTLE_PROBABILITY_PREFIX = "agent_throttle_prob_"
THROTTLE_PROBABILITY_KEY = "agent_throttle_prob"

# Kayda yazılan ajan sütunları (BVR-Viewer "Ajan" paneli bunları okur).
INSIGHT_COLUMNS = (
    [f"{MANEUVER_PROBABILITY_PREFIX}{action_name}" for action_name in ACTION_NAMES]
    + [f"{THROTTLE_PROBABILITY_PREFIX}{name}" for name in THROTTLE_NAMES]
    + ["agent_fire_prob", "agent_fire_request", "agent_value"]
    + [f"agent_reward_{part}" for part in REWARD_PARTS]
    + ["agent_step_reward", "agent_return", "agent_maneuver_inputs_text",
       "agent_throttle_inputs_text", "agent_fire_inputs_text"]
)


def insight_channel(column):
    channel = dict(key=column, type="number", label=column, group="ajan")
    if column == "agent_fire_prob":
        channel.update(type="percent", label="at", group="olasılık")
    elif column == "agent_fire_request":
        channel.update(type="flag", label="At isteği")
    elif column == "agent_value":
        channel.update(label="Beklenti")
    elif column.startswith("agent_reward_") or column in ("agent_step_reward", "agent_return"):
        channel.update(label=column[len("agent_"):].replace("reward_", "ödül: "), group="ödül")
    elif column.endswith("_text"):
        text_labels = {
            "agent_maneuver_inputs_text": "Manevra",
            "agent_throttle_inputs_text": "İtki",
            "agent_fire_inputs_text": "Ateş",
        }
        channel.update(type="text", label=text_labels.get(column, column))
    return channel


def decision_channels(columns=()):
    options = [c[len(MANEUVER_PROBABILITY_PREFIX):] for c in columns if c.startswith(MANEUVER_PROBABILITY_PREFIX)]
    throttle_options = [c[len(THROTTLE_PROBABILITY_PREFIX):] for c in columns if c.startswith(THROTTLE_PROBABILITY_PREFIX)]
    distributions = []
    if options:
        distributions.append(dict(key=MANEUVER_PROBABILITY_KEY, type="distribution", options=options,
                                  label="Manevra olasılıkları", group="olasılık"))
    if throttle_options:
        distributions.append(dict(key=THROTTLE_PROBABILITY_KEY, type="distribution", options=throttle_options,
                                  label="İtki olasılıkları", group="olasılık"))
    other_columns = [c for c in columns if not c.startswith((MANEUVER_PROBABILITY_PREFIX, THROTTLE_PROBABILITY_PREFIX))]
    return list(DECISION_CHANNELS) + distributions + [insight_channel(c) for c in other_columns]


def group_maneuver_probabilities(annotations):
    probabilities = {k[len(MANEUVER_PROBABILITY_PREFIX):]: v for k, v in annotations.items()
                     if k.startswith(MANEUVER_PROBABILITY_PREFIX)}
    throttle_probs = {k[len(THROTTLE_PROBABILITY_PREFIX):]: v for k, v in annotations.items()
                      if k.startswith(THROTTLE_PROBABILITY_PREFIX)}
    grouped = {k: v for k, v in annotations.items()
               if not k.startswith((MANEUVER_PROBABILITY_PREFIX, THROTTLE_PROBABILITY_PREFIX))}
    if probabilities:
        grouped[MANEUVER_PROBABILITY_KEY] = probabilities
    if throttle_probs:
        grouped[THROTTLE_PROBABILITY_KEY] = throttle_probs
    return grouped


def agent_annotate(columns):
    def annotate(decision):
        insight = decision.insight or {}
        row = dict(decision_annotations(decision))
        row.update({c: insight[c] for c in columns if insight.get(c, "") != ""})
        return group_maneuver_probabilities(row)
    return annotate


# Bir grup gözlemin iç bilgileri. Dönüş: dict(maneuver_probabilities (n×10), fire_probability (n): P(at),
# fire_request (n): sınavın deterministik "at" kararı (P(at) > %50 → 1; atış ardışık onayla), value (n), importance {çıktı: (n×girdi) payları}).
def decision_insights(model, observations):
    policy = model.policy
    observation_tensor = policy.obs_to_tensor(observations)[0].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        maneuver_distribution, throttle_distribution, fire_distribution = policy.get_distribution(observation_tensor).distribution
        maneuver_probabilities = maneuver_distribution.probs
        throttle_probabilities = throttle_distribution.probs
        chosen_maneuvers = maneuver_probabilities.argmax(dim=1)
        chosen_throttles = throttle_probabilities.argmax(dim=1)
        outputs = {"manevra": maneuver_distribution.log_prob(chosen_maneuvers),
                   "itki": throttle_distribution.log_prob(chosen_throttles),
                   "ateş": fire_distribution.logits[:, FIRE_INDEX] - fire_distribution.logits[:, 0],   # log P(at) − log P(atma)
                   "beklenti": policy.predict_values(observation_tensor).squeeze(-1)}
        gradients = {head: torch.autograd.grad(output.sum(), observation_tensor, retain_graph=True)[0]
                     for head, output in outputs.items()}
    importance = {head: importance_shares(gradient, observation_tensor) for head, gradient in gradients.items()}
    fire_probability = fire_distribution.probs[:, FIRE_INDEX].detach().cpu().numpy()
    insights = dict(maneuver_probabilities=maneuver_probabilities.detach().cpu().numpy(),
                    throttle_probabilities=throttle_probabilities.detach().cpu().numpy(),
                    fire_probability=fire_probability,
                    fire_request=(fire_probability > 0.5).astype(np.int64),
                    value=outputs["beklenti"].detach().cpu().numpy(),
                    importance=importance)
    return insights


def recurrent_decision_insights(model, obs, h_before, truth_state=None):
    """GRU (v6) aktoru icin |gradyan x girdi| onem paylari + opsiyonel Asimetrik Kritik V(s) (yalniz kayit/telemetri)."""
    policy = model.policy
    policy.set_training_mode(False)
    obs_arr = np.asarray(obs, dtype=np.float32)
    if obs_arr.ndim == 1:
        obs_arr = obs_arr[None, :]
    obs_t = torch.tensor(obs_arr, dtype=torch.float32, device=policy.device).unsqueeze(1).requires_grad_(True)
    h_det = h_before.detach().to(policy.device)
    with torch.enable_grad():
        dist, _ = policy.actor_sequence_distribution(obs_t, h_det, None)
        maneuver_dist, throttle_dist, fire_dist = dist.distribution
        maneuver_probs = maneuver_dist.probs
        throttle_probs = throttle_dist.probs
        chosen_maneuvers = maneuver_probs.argmax(dim=1)
        chosen_throttles = throttle_probs.argmax(dim=1)
        outputs = {
            "manevra": maneuver_dist.log_prob(chosen_maneuvers),
            "itki": throttle_dist.log_prob(chosen_throttles),
            "ateş": fire_dist.logits[:, FIRE_INDEX] - fire_dist.logits[:, 0],
        }
        gradients = {
            head: torch.autograd.grad(output.sum(), obs_t, retain_graph=True)[0].squeeze(1)
            for head, output in outputs.items()
        }
    obs_2d = obs_t.squeeze(1)
    importance = {head: importance_shares(gradient, obs_2d) for head, gradient in gradients.items()}
    fire_prob = fire_dist.probs[:, FIRE_INDEX].detach().cpu().numpy()

    value_arr = np.full((obs_arr.shape[0],), np.nan, dtype=np.float32)
    with torch.no_grad():
        if getattr(policy, "asymmetric_critic", False):
            if truth_state is not None:
                st_arr = np.asarray(truth_state, dtype=np.float32)
                if st_arr.ndim == 1:
                    st_arr = st_arr[None, :]
                st_t = torch.from_numpy(st_arr).to(policy.device)
                value_arr = policy.predict_values_from_state(st_t).squeeze(-1).cpu().numpy()
        else:
            value_arr = policy.predict_values_from_state(obs_2d.detach()).squeeze(-1).cpu().numpy()

    return dict(
        maneuver_probabilities=maneuver_probs.detach().cpu().numpy(),
        throttle_probabilities=throttle_probs.detach().cpu().numpy(),
        fire_probability=fire_prob,
        fire_request=(fire_prob > 0.5).astype(np.int64),
        value=value_arr,
        importance=importance,
    )


# |gradyan × girdi|, her satır kendi toplamına bölünür (karar başına %100).
def importance_shares(gradient, observation_tensor):
    attribution = (gradient * observation_tensor).abs().detach()
    shares = attribution / attribution.sum(dim=1, keepdim=True).clamp_min(1e-12)
    shares_array = shares.cpu().numpy()
    return shares_array


# Kayda gidecek sütunlar ({sütun: değer}), bir gözlem için (row: insights'taki sıra). Adlar combat_env.INSIGHT_COLUMNS.
# is_fire_unlocked False ise tetik kilitlidir: ateş girdisi yerine "tetik kilitli" yazılır.
def insight_columns(insights, row, feature_names, is_fire_unlocked=True):
    columns = {f"agent_prob_{action_name}": round(float(insights["maneuver_probabilities"][row][index]), 4)
               for index, action_name in enumerate(ACTION_NAMES)}
    columns.update({f"agent_throttle_prob_{name}": round(float(insights["throttle_probabilities"][row][index]), 4)
                    for index, name in enumerate(THROTTLE_NAMES)})
    columns["agent_fire_prob"] = round(float(insights["fire_probability"][row]), 4)
    val = float(insights["value"][row])
    if np.isfinite(val):
        columns["agent_value"] = round(val, 4)
    columns["agent_maneuver_inputs_text"] = top_inputs_text(insights["importance"]["manevra"][row], feature_names)
    columns["agent_throttle_inputs_text"] = top_inputs_text(insights["importance"]["itki"][row], feature_names)
    columns["agent_fire_inputs_text"] = (top_inputs_text(insights["importance"]["ateş"][row], feature_names)
                                         if (is_fire_unlocked) else "tetik kilitli")
    return columns


# "düşman: menzil / Rmax'ım %31, ben: geçen süre %12, ...": bir kararın en etkili girdileri.
def top_inputs_text(shares, feature_names):
    top_indexes = np.argsort(shares)[::-1][:TOP_INPUT_COUNT]
    text = ", ".join(f"{feature_names[index][1]} %{shares[index] * 100:.0f}" for index in top_indexes)
    return text


class ImportanceCollector:
    """Bir sınavın kararlarından önem toplar: her çıktı için karar başına payların ortalaması.
    Ateş çıktısı yalnız atış mümkünken (rafta füze var, düşman görünüyor) toplanır; başka anda ateş kararının etkisi yok."""

    def __init__(self):
        self.feature_names = observation_feature_names(ACTION_NAMES, THROTTLE_NAMES)
        self.sums = {head: np.zeros(len(self.feature_names)) for head in HEADS}
        self.counts = {head: 0 for head in HEADS}

    # rows_mask: sayılacak satırlar (sınavda hâlâ uçan ortamlar). can_fire_mask: atış mümkün olan satırlar.
    def add(self, insights, rows_mask, can_fire_mask):
        for head in HEADS:
            head_mask = (rows_mask & can_fire_mask) if (head == "ateş") else rows_mask
            shares = insights["importance"][head][head_mask]
            self.sums[head] += shares.sum(axis=0)
            self.counts[head] += len(shares)

    # Özet: {çıktı: dict(groups={grup: pay}, top=[(girdi, pay)], decisions=karar sayısı)}; kararı olmayan çıktı None.
    def summary(self):
        result = {}
        for head in HEADS:
            head_summary = None
            if (self.counts[head] > 0):
                shares = self.sums[head] / self.counts[head]
                groups = collections.OrderedDict()
                for (group, _), share in zip(self.feature_names, shares):
                    groups[group] = groups.get(group, 0.0) + float(share)
                top_indexes = np.argsort(shares)[::-1][:TOP_FEATURE_COUNT]
                head_summary = dict(groups=dict(groups),
                                    top=[(self.feature_names[index][1], float(shares[index])) for index in top_indexes],
                                    all=[(self.feature_names[i][0], self.feature_names[i][1], float(shares[i]))
                                         for i in range(len(self.feature_names))],
                                    decisions=self.counts[head])
            result[head] = head_summary
        return result
