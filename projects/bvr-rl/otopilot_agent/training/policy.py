"""Tetik maskeli PPO politikasi ve siralanmamis fuze yuvalari icin Attention Pooling ozellik cikaricisi.

Mimari (tam-1):
  45 duz girdi (kendim 15 + dusman 14 + sayilar 4 + gecmis 12) ----------+
  4 x 13 dusman fuzesi (siralanmamis) -> Masked Attention Pooling (32) --+-> 109 vektor -> [256, 256] Aktor / Kritik
  4 x 8  kendi fuzem   (siralanmamis) -> Masked Attention Pooling (32) --+
"""
from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from otopilot_agent.env.actions import FIRE_LOGIT_INDEX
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

MASK_LOGIT_VALUE = -1e8


class MaskedAttentionPool(nn.Module):
    """Permutasyon degismez (sira bagimsiz) maskeli Attention Pooling kodlayicisi.
    Girdi: (B, N, D) — slot[:, :, 0] var_mi bayragi (>= 0.5 dolu, < 0.5 bos).
    Tum yuvalar bossa sifir vektoru doner (NaN uretmez, gradyan temiz akar)."""

    def __init__(self, input_dim: int, embed_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.score = nn.Linear(embed_dim, 1)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        # slots: (B, N, D)
        present = slots[:, :, 0] > 0.5                             # (B, N)
        any_present = present.any(dim=1, keepdim=True)             # (B, 1)
        h = self.encoder(slots)                                    # (B, N, E)
        raw_scores = self.score(h).squeeze(-1)                     # (B, N)
        masked_scores = raw_scores.masked_fill(~present, -1e9)
        # Tum yuvalar bossa softmax'a guvenli sahte skor verip ciktiyi 0 ile carpariz (NaN yok)
        safe_scores = torch.where(any_present, masked_scores, torch.zeros_like(masked_scores))
        weights = torch.softmax(safe_scores, dim=1)                # (B, N)
        weights = weights * present.to(weights.dtype)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)       # (B, E)
        return pooled * any_present.to(pooled.dtype)


class MissileAttentionExtractor(BaseFeaturesExtractor):
    """tam-1 (129 ham girdi) -> 45 duz + 32 dusman fuzesi + 32 kendi fuzem = 109 birlesik vektor."""

    def __init__(self, observation_space: gym.spaces.Box, missile_embed_dim: int = 32):
        obs_dim = int(observation_space.shape[0])
        past_dim = obs_dim - PAST_ACTION_START
        flat_dim = ENEMY_MISSILE_START + (MISSILE_COUNT_END - MISSILE_COUNT_START) + past_dim
        features_dim = flat_dim + 2 * missile_embed_dim
        super().__init__(observation_space, features_dim=features_dim)
        self.enemy_missile_pool = MaskedAttentionPool(ENEMY_MISSILE_SIZE, missile_embed_dim)
        self.own_missile_pool = MaskedAttentionPool(OWN_MISSILE_SIZE, missile_embed_dim)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        batch = observations.shape[0]
        flat = torch.cat(
            [
                observations[:, :ENEMY_MISSILE_START],
                observations[:, MISSILE_COUNT_START:MISSILE_COUNT_END],
                observations[:, PAST_ACTION_START:],
            ],
            dim=1,
        )
        enemy_slots = observations[:, ENEMY_MISSILE_START:ENEMY_MISSILE_END].reshape(
            batch, ENEMY_MISSILE_SLOTS, ENEMY_MISSILE_SIZE
        )
        own_slots = observations[:, OWN_MISSILE_START:OWN_MISSILE_END].reshape(
            batch, OWN_MISSILE_SLOTS, OWN_MISSILE_SIZE
        )
        enemy_ctx = self.enemy_missile_pool(enemy_slots)
        own_ctx = self.own_missile_pool(own_slots)
        return torch.cat([flat, enemy_ctx, own_ctx], dim=1)


class LayerNormMlpExtractor(nn.Module):
    """Aktor ve kritik icin her gizli katmanda Linear -> LayerNorm -> SiLU uygulayan MLP cikarici."""

    def __init__(
        self,
        feature_dim: int,
        net_arch: list[int] | dict[str, list[int]],
        activation_fn: type[nn.Module] = nn.SiLU,
        device: torch.device | str = "auto",
    ):
        super().__init__()
        if isinstance(net_arch, dict):
            pi_dims = list(net_arch.get("pi", []))
            vf_dims = list(net_arch.get("vf", []))
        else:
            pi_dims = list(net_arch)
            vf_dims = list(net_arch)

        pi_layers: list[nn.Module] = []
        last_pi = feature_dim
        for dim in pi_dims:
            pi_layers.extend([nn.Linear(last_pi, dim), nn.LayerNorm(dim), activation_fn()])
            last_pi = dim

        vf_layers: list[nn.Module] = []
        last_vf = feature_dim
        for dim in vf_dims:
            vf_layers.extend([nn.Linear(last_vf, dim), nn.LayerNorm(dim), activation_fn()])
            last_vf = dim

        self.latent_dim_pi = last_pi
        self.latent_dim_vf = last_vf
        self.policy_net = nn.Sequential(*pi_layers).to(device)
        self.value_net = nn.Sequential(*vf_layers).to(device)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class MaskedActorCriticPolicy(ActorCriticPolicy):
    masked_logit_index = FIRE_LOGIT_INDEX
    mask_observation_index = CAN_FIRE_INDEX
    throttle_entropy_scale = 0.15
    fire_entropy_scale = 0.05

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", MissileAttentionExtractor)
        kwargs.setdefault("features_extractor_kwargs", {"missile_embed_dim": 32})
        kwargs.setdefault("activation_fn", nn.SiLU)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = LayerNormMlpExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

    def _masked_distribution(self, obs, latent_pi):
        index = self.masked_logit_index
        raw_logits = self.action_net(latent_pi)
        is_locked = obs[:, self.mask_observation_index] < 0.5
        masked_fire_logit = torch.where(
            is_locked,
            raw_logits.new_full((raw_logits.shape[0],), MASK_LOGIT_VALUE),
            raw_logits[:, index],
        )
        logits = torch.cat([raw_logits[:, :index], masked_fire_logit.unsqueeze(1), raw_logits[:, index + 1 :]], dim=1)
        return self.action_dist.proba_distribution(action_logits=logits)

    def _latents(self, obs):
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        return latent_pi, latent_vf

    def forward(self, obs, deterministic=False):
        latent_pi, latent_vf = self._latents(obs)
        values = self.value_net(latent_vf)
        distribution = self._masked_distribution(obs, latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions):
        latent_pi, latent_vf = self._latents(obs)
        distribution = self._masked_distribution(obs, latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        maneuver_entropy, throttle_entropy, fire_entropy = [head.entropy() for head in distribution.distribution]
        entropy = (
            maneuver_entropy
            + self.throttle_entropy_scale * throttle_entropy
            + self.fire_entropy_scale * fire_entropy
        )
        return values, log_prob, entropy

    def get_distribution(self, obs):
        features = self.extract_features(obs)
        pi_features = features if self.share_features_extractor else features[0]
        latent_pi = self.mlp_extractor.forward_actor(pi_features)
        return self._masked_distribution(obs, latent_pi)
