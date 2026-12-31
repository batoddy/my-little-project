"""Ajan v6: GRU(128) hafizali Aktor + Duz MLP Asimetrik Ayricalikli Kritik politikasi.

Mimari:
  Aktor (egitim + test, %100 gercekci sensor):
    obs (100) -> SensorAttentionExtractor (96) -> GRU(128) + LayerNorm -> [h(128), x(96)] (224)
              -> pi_mlp [256, 256] (LayerNorm + SiLU) -> Maskeli [9 manevra, 3 itki, 2 ates]
  Kritik (YALNIZCA egitimde, GRU yok):
    state (134 = tam-1 129 + 5 sensor bayragi) -> TruthAttentionExtractor (114)
              -> vf_mlp [256, 256] (LayerNorm + SiLU) -> V(s)
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from stable_baselines3.common.policies import BasePolicy

from otopilot_agent.env.actions import ACTION_NVEC, FIRE_LOGIT_INDEX
from otopilot_agent.env.observation import (
    CAN_FIRE_INDEX,
    ENEMY_MISSILE_END,
    ENEMY_MISSILE_SIZE,
    ENEMY_MISSILE_SLOTS,
    ENEMY_MISSILE_START,
    MISSILE_COUNT_END,
    MISSILE_COUNT_START,
    OWN_MISSILE_END,
    OWN_MISSILE_SIZE,
    OWN_MISSILE_SLOTS,
    OWN_MISSILE_START,
    PAST_ACTION_START,
)
from otopilot_agent.env.observation_sensor import (
    SENSOR_COUNT_END,
    SENSOR_COUNT_START,
    SENSOR_OWN_MISSILE_END,
    SENSOR_OWN_MISSILE_START,
    SENSOR_PAST_ACTION_START,
    SENSOR_WARNING_END,
    SENSOR_WARNING_SIZE,
    SENSOR_WARNING_SLOTS,
    SENSOR_WARNING_START,
)
from otopilot_agent.training.policy import MASK_LOGIT_VALUE, MaskedAttentionPool


def _make_mlp(in_dim: int, hidden_dims: tuple[int, ...] | list[int]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    last = in_dim
    for d in hidden_dims:
        layers.extend([nn.Linear(last, int(d)), nn.LayerNorm(int(d)), nn.SiLU()])
        last = int(d)
    return nn.Sequential(*layers), last


class SensorAttentionExtractor(nn.Module):
    """tam-2-sensor (100 ham float) -> 48 duz + 16 fuze uyarisi + 32 kendi fuzem = 96 ozellik."""

    def __init__(self, obs_dim: int = 100, warn_embed_dim: int = 16, own_embed_dim: int = 32):
        super().__init__()
        past_dim = obs_dim - SENSOR_PAST_ACTION_START
        flat_dim = SENSOR_WARNING_START + (SENSOR_COUNT_END - SENSOR_COUNT_START) + past_dim
        self.features_dim = flat_dim + warn_embed_dim + own_embed_dim
        self.warn_pool = MaskedAttentionPool(SENSOR_WARNING_SIZE, warn_embed_dim)
        self.own_pool = MaskedAttentionPool(OWN_MISSILE_SIZE, own_embed_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead_shape = obs.shape[:-1]
        flat_obs = obs.reshape(-1, obs.shape[-1])
        n = flat_obs.shape[0]
        flat = torch.cat(
            [
                flat_obs[:, :SENSOR_WARNING_START],
                flat_obs[:, SENSOR_COUNT_START:SENSOR_COUNT_END],
                flat_obs[:, SENSOR_PAST_ACTION_START:],
            ],
            dim=-1,
        )
        warn_slots = flat_obs[:, SENSOR_WARNING_START:SENSOR_WARNING_END].reshape(
            n, SENSOR_WARNING_SLOTS, SENSOR_WARNING_SIZE
        )
        own_slots = flat_obs[:, SENSOR_OWN_MISSILE_START:SENSOR_OWN_MISSILE_END].reshape(
            n, OWN_MISSILE_SLOTS, OWN_MISSILE_SIZE
        )
        out = torch.cat([flat, self.warn_pool(warn_slots), self.own_pool(own_slots)], dim=-1)
        return out.reshape(*lead_shape, self.features_dim)


class TruthAttentionExtractor(nn.Module):
    """state_truth (134 ham float) -> 50 duz + 32 gercek dusman fuzesi + 32 kendi fuzem = 114 ozellik."""

    def __init__(self, state_dim: int = 134, missile_embed_dim: int = 32):
        super().__init__()
        tail_dim = state_dim - PAST_ACTION_START
        flat_dim = ENEMY_MISSILE_START + (MISSILE_COUNT_END - MISSILE_COUNT_START) + tail_dim
        self.features_dim = flat_dim + 2 * missile_embed_dim
        self.enemy_pool = MaskedAttentionPool(ENEMY_MISSILE_SIZE, missile_embed_dim)
        self.own_pool = MaskedAttentionPool(OWN_MISSILE_SIZE, missile_embed_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        lead_shape = state.shape[:-1]
        flat_st = state.reshape(-1, state.shape[-1])
        n = flat_st.shape[0]
        flat = torch.cat(
            [
                flat_st[:, :ENEMY_MISSILE_START],
                flat_st[:, MISSILE_COUNT_START:MISSILE_COUNT_END],
                flat_st[:, PAST_ACTION_START:],
            ],
            dim=-1,
        )
        enemy_slots = flat_st[:, ENEMY_MISSILE_START:ENEMY_MISSILE_END].reshape(
            n, ENEMY_MISSILE_SLOTS, ENEMY_MISSILE_SIZE
        )
        own_slots = flat_st[:, OWN_MISSILE_START:OWN_MISSILE_END].reshape(
            n, OWN_MISSILE_SLOTS, OWN_MISSILE_SIZE
        )
        out = torch.cat([flat, self.enemy_pool(enemy_slots), self.own_pool(own_slots)], dim=-1)
        return out.reshape(*lead_shape, self.features_dim)


class RecurrentAsymmetricPolicy(BasePolicy):
    """GRU(128) Aktor + Duz MLP Asimetrik Kritik (veya simetrik yedek)."""

    masked_logit_index = FIRE_LOGIT_INDEX
    mask_observation_index = CAN_FIRE_INDEX
    throttle_entropy_scale = 0.15
    fire_entropy_scale = 0.05

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.spaces.MultiDiscrete,
        lr_schedule,
        *,
        gru_hidden_size: int = 128,
        pi_net: tuple[int, ...] | list[int] = (256, 256),
        vf_net: tuple[int, ...] | list[int] = (256, 256),
        asymmetric_critic: bool = True,
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            observation_space,
            action_space,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )
        self.gru_hidden_size = int(gru_hidden_size)
        self.pi_net_dims = tuple(int(x) for x in pi_net)
        self.vf_net_dims = tuple(int(x) for x in vf_net)
        self.is_dict_space = isinstance(observation_space, gym.spaces.Dict)
        self.asymmetric_critic = bool(asymmetric_critic and self.is_dict_space and "state" in observation_space.spaces)

        obs_dim = int(observation_space["obs"].shape[0]) if self.is_dict_space else int(observation_space.shape[0])
        state_dim = int(observation_space["state"].shape[0]) if self.asymmetric_critic else obs_dim

        # Aktor kolu (egitim + test)
        self.actor_extractor = SensorAttentionExtractor(obs_dim=obs_dim, warn_embed_dim=16, own_embed_dim=32)
        self.gru = nn.GRU(self.actor_extractor.features_dim, self.gru_hidden_size, num_layers=1, batch_first=True)
        self.gru_norm = nn.LayerNorm(self.gru_hidden_size)
        self.pi_mlp, pi_out = _make_mlp(self.gru_hidden_size + self.actor_extractor.features_dim, self.pi_net_dims)
        self.action_dist = MultiCategoricalDistribution(list(ACTION_NVEC))
        self.action_net = nn.Linear(pi_out, int(sum(ACTION_NVEC)))

        # Kritik kolu (yalnizca egitimde; GRU yok!)
        if self.asymmetric_critic:
            self.critic_extractor = TruthAttentionExtractor(state_dim=state_dim, missile_embed_dim=32)
            vf_in = self.critic_extractor.features_dim
        else:
            self.critic_extractor = SensorAttentionExtractor(obs_dim=obs_dim, warn_embed_dim=16, own_embed_dim=32)
            vf_in = self.critic_extractor.features_dim
        self.vf_mlp, vf_out = _make_mlp(vf_in, self.vf_net_dims)
        self.value_net = nn.Linear(vf_out, 1)

        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1.0), **(self.optimizer_kwargs or {}))

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data.update(
            gru_hidden_size=self.gru_hidden_size,
            pi_net=self.pi_net_dims,
            vf_net=self.vf_net_dims,
            asymmetric_critic=self.asymmetric_critic,
        )
        return data

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        dev = device if device is not None else self.device
        return torch.zeros((1, batch_size, self.gru_hidden_size), dtype=torch.float32, device=dev)

    def _run_gru(
        self,
        x_seq: torch.Tensor,
        h_in: torch.Tensor,
        episode_starts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x_seq: (B, T, F), h_in: (1, B, H), episode_starts: (B, T) float/bool (1=sifirla)."""
        if episode_starts is None or not bool(torch.any(episode_starts > 0.5).item()):
            return self.gru(x_seq, h_in)

        batch_size, seq_len, _ = x_seq.shape
        outputs = []
        h = h_in
        for t in range(seq_len):
            keep = (1.0 - episode_starts[:, t].to(h.dtype)).view(1, batch_size, 1)
            h = h * keep
            out_t, h = self.gru(x_seq[:, t : t + 1, :], h)
            outputs.append(out_t)
        return torch.cat(outputs, dim=1), h

    def _masked_distribution_from_logits(self, raw_logits: torch.Tensor, obs_flat: torch.Tensor):
        idx = self.masked_logit_index
        is_locked = obs_flat[:, self.mask_observation_index] < 0.5
        masked_fire = torch.where(
            is_locked,
            raw_logits.new_full((raw_logits.shape[0],), MASK_LOGIT_VALUE),
            raw_logits[:, idx],
        )
        logits = torch.cat([raw_logits[:, :idx], masked_fire.unsqueeze(1), raw_logits[:, idx + 1 :]], dim=1)
        return self.action_dist.proba_distribution(action_logits=logits)

    def actor_sequence_distribution(
        self,
        obs_seq: torch.Tensor,
        h_in: torch.Tensor,
        episode_starts: torch.Tensor | None = None,
    ):
        """obs_seq: (B, T, 100) -> (MultiCategoricalDistribution over B*T, h_out (1, B, H))."""
        b, t, d = obs_seq.shape
        x_seq = self.actor_extractor(obs_seq)
        gru_out, h_out = self._run_gru(x_seq, h_in, episode_starts)
        pi_in = torch.cat([self.gru_norm(gru_out), x_seq], dim=-1)
        latent_pi = self.pi_mlp(pi_in)
        raw_logits = self.action_net(latent_pi).reshape(b * t, -1)
        dist = self._masked_distribution_from_logits(raw_logits, obs_seq.reshape(b * t, d))
        return dist, h_out

    def predict_values_from_state(self, state_tensor: torch.Tensor) -> torch.Tensor:
        """state_tensor: (..., state_dim) -> (..., 1)."""
        vf_feat = self.critic_extractor(state_tensor)
        return self.value_net(self.vf_mlp(vf_feat))

    def forward_step(
        self,
        obs_input: dict[str, torch.Tensor] | torch.Tensor,
        h_in: torch.Tensor,
        episode_starts: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tek adimlik (T=1) rollout/egitim adimi: (actions, values, log_probs, h_next)."""
        obs = obs_input["obs"] if isinstance(obs_input, dict) else obs_input
        state = obs_input["state"] if (self.asymmetric_critic and isinstance(obs_input, dict)) else obs
        obs_seq = obs.unsqueeze(1)
        ep_seq = episode_starts.unsqueeze(1) if episode_starts is not None else None

        dist, h_next = self.actor_sequence_distribution(obs_seq, h_in, ep_seq)
        actions = dist.get_actions(deterministic=deterministic)
        log_prob = dist.log_prob(actions)
        values = self.predict_values_from_state(state)
        return actions, values, log_prob, h_next

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        state_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        h_in: torch.Tensor,
        episode_starts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B, T, ...) sekansi icin (values (B*T,), log_prob (B*T,), weighted_entropy (B*T,))."""
        b, t = obs_seq.shape[:2]
        dist, _ = self.actor_sequence_distribution(obs_seq, h_in, episode_starts)
        flat_actions = actions_seq.reshape(b * t, -1)
        log_prob = dist.log_prob(flat_actions)
        man_ent, thr_ent, fire_ent = [head.entropy() for head in dist.distribution]
        entropy = man_ent + self.throttle_entropy_scale * thr_ent + self.fire_entropy_scale * fire_ent
        vf_in = state_seq if self.asymmetric_critic else obs_seq
        values = self.predict_values_from_state(vf_in).reshape(b * t)
        return values, log_prob, entropy

    def predict_action_only(
        self,
        obs_np: np.ndarray,
        h_state: torch.Tensor | None = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Test / mac cikarimi: YALNIZCA obs (100) + h_state kullanir, Kritik hic calismaz!"""
        self.set_training_mode(False)
        obs_arr = np.asarray(obs_np, dtype=np.float32)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr[None, :]
        b = obs_arr.shape[0]
        h = self.init_hidden(b, self.device) if h_state is None else h_state.to(self.device)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_arr).to(self.device).unsqueeze(1)
            dist, h_next = self.actor_sequence_distribution(obs_t, h, None)
            actions = dist.get_actions(deterministic=deterministic).cpu().numpy()
        return (actions[0] if obs_np.ndim == 1 else actions), h_next

    # BasePolicy soyut metodu (SB3 uyumlulugu icin)
    def _predict(self, observation, deterministic: bool = False) -> torch.Tensor:
        obs = observation["obs"] if isinstance(observation, dict) else observation
        h = self.init_hidden(obs.shape[0], obs.device)
        dist, _ = self.actor_sequence_distribution(obs.unsqueeze(1), h, None)
        return dist.get_actions(deterministic=deterministic)

    def predict_values(self, obs_input) -> torch.Tensor:
        state = obs_input["state"] if (self.asymmetric_critic and isinstance(obs_input, dict)) else (
            obs_input["obs"] if isinstance(obs_input, dict) else obs_input
        )
        return self.predict_values_from_state(state)

    def set_actor_trainable(self, trainable: bool) -> None:
        """Asama 2 kritik on-isitma: aktoru ve GRU'yu dondurur, yalniz kritik agini acik birakir."""
        for mod in (self.actor_extractor, self.gru, self.gru_norm, self.pi_mlp, self.action_net):
            for p in mod.parameters():
                p.requires_grad = trainable
