"""KL-capali PPO algoritmasi ve Asama 2 kritik on-isitma icin aktor dondurma yardimcisi."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

from otopilot_agent.training.policy import MaskedActorCriticPolicy


def set_actor_trainable(policy: MaskedActorCriticPolicy, trainable: bool) -> None:
    """Asama 2'de aktoru dondurup yalniz kritik agini egitmek icin requires_grad anahtari."""
    for mod in (policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net):
        for p in mod.parameters():
            p.requires_grad = trainable


class KLAnchoredPPO(PPO):
    """Ilk kl_decay_steps boyunca BC politikasina sonumlenen KL cezasi (beta: kl_beta_start -> kl_beta_min) ekleyen PPO."""

    def __init__(
        self,
        *args,
        bc_policy=None,
        kl_beta_start: float = 0.06,
        kl_beta_min: float = 0.00,
        kl_decay_steps: int = 500_000,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.bc_policy = bc_policy
        self.kl_beta_start = float(kl_beta_start)
        self.kl_beta_min = float(kl_beta_min)
        self.kl_decay_steps = max(1, int(kl_decay_steps))
        self.current_kl_beta = float(kl_beta_start) if bc_policy is not None else 0.0
        self.last_kl_value = 0.0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0
        self.last_clip_fraction = 0.0
        self.last_approx_kl = 0.0
        self.last_explained_variance = 0.0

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
            self.current_kl_beta = self.kl_beta_min + (self.kl_beta_start - self.kl_beta_min) * frac
        else:
            self.current_kl_beta = 0.0

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)

        kl_vals, pg_vals, vf_vals, clip_vals, akl_vals = [], [], [], [], []
        for _ in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions.long()
                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                log_ratio = log_prob - rollout_data.old_log_prob
                ratio = torch.exp(log_ratio)
                policy_loss = -torch.min(
                    advantages * ratio,
                    advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range),
                ).mean()
                value_loss = F.mse_loss(rollout_data.returns, values)
                entropy_loss = -torch.mean(entropy)

                kl_term = self._kl_to_bc(rollout_data.observations)
                kl_vals.append(float(kl_term.detach().cpu().item()))
                pg_vals.append(float(policy_loss.detach().cpu().item()))
                vf_vals.append(float(value_loss.detach().cpu().item()))
                with torch.no_grad():
                    clip_vals.append(float(((ratio - 1.0).abs() > clip_range).float().mean().item()))
                    akl_vals.append(float(((ratio - 1.0) - log_ratio).mean().item()))
                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.current_kl_beta * kl_term
                )

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

        self._n_updates += self.n_epochs
        self.last_kl_value = float(np.mean(kl_vals)) if kl_vals else 0.0
        self.last_policy_loss = float(np.mean(pg_vals)) if pg_vals else 0.0
        self.last_value_loss = float(np.mean(vf_vals)) if vf_vals else 0.0
        self.last_clip_fraction = float(np.mean(clip_vals)) if clip_vals else 0.0
        self.last_approx_kl = float(np.mean(akl_vals)) if akl_vals else 0.0

        y_pred = self.rollout_buffer.values.flatten()
        y_true = self.rollout_buffer.returns.flatten()
        var_y = float(np.var(y_true))
        self.last_explained_variance = float(1.0 - np.var(y_true - y_pred) / var_y) if var_y > 1e-8 else 0.0
