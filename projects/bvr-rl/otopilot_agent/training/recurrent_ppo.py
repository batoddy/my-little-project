"""SB3 PPO alt sinifi olarak 32-adimlik sekansli BPTT + Asimetrik Kritik + KL-Capali GRU PPO.

SB3'un learn(), SubprocVecEnv, callback, .zip kaydetme/yukleme ve optimizer altyapisini aynen kullanir.
Yalnizca iki metot genisletilir:
  1. collect_rollouts(): her adimda GRU gizli durumunu (h_t) ve referans BC GRU durumunu tasir/saklar.
  2. train(): rollout'u tekil adimlar yerine seq_len adimlik ardisik seritlere (chunk) bolup karistirir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from otopilot_agent.training.policy_gru import RecurrentAsymmetricPolicy


@dataclass
class SequenceBatch:
    obs: torch.Tensor            # (B, T, obs_dim)
    state: torch.Tensor          # (B, T, state_dim)
    actions: torch.Tensor        # (B, T, 3)
    old_log_prob: torch.Tensor   # (B*T,)
    advantages: torch.Tensor     # (B*T,)
    returns: torch.Tensor        # (B*T,)
    episode_starts: torch.Tensor # (B, T)
    h_init: torch.Tensor         # (1, B, H)
    h_ref_init: torch.Tensor     # (1, B, H)


class SequenceRolloutBuffer:
    """(n_steps, n_envs, ...) duzeninde rollout ve GRU baslangic durumlarini tutan hafif tampon."""

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        gru_hidden_size: int,
        gamma: float,
        gae_lambda: float,
        device: torch.device,
    ):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gru_hidden_size = gru_hidden_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.reset()

    def reset(self) -> None:
        s, e = self.n_steps, self.n_envs
        self.obs = np.zeros((s, e, self.obs_dim), dtype=np.float32)
        self.state = np.zeros((s, e, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((s, e, self.action_dim), dtype=np.int64)
        self.rewards = np.zeros((s, e), dtype=np.float32)
        self.episode_starts = np.zeros((s, e), dtype=np.float32)
        self.values = np.zeros((s, e), dtype=np.float32)
        self.log_probs = np.zeros((s, e), dtype=np.float32)
        self.h_in = np.zeros((s, e, self.gru_hidden_size), dtype=np.float32)
        self.h_ref_in = np.zeros((s, e, self.gru_hidden_size), dtype=np.float32)
        self.advantages = np.zeros((s, e), dtype=np.float32)
        self.returns = np.zeros((s, e), dtype=np.float32)
        self.pos = 0

    def add(self, obs, state, actions, rewards, episode_starts, values, log_probs, h_in, h_ref_in) -> None:
        i = self.pos
        self.obs[i] = obs
        self.state[i] = state
        self.actions[i] = actions
        self.rewards[i] = rewards
        self.episode_starts[i] = episode_starts
        self.values[i] = values
        self.log_probs[i] = log_probs
        self.h_in[i] = h_in
        self.h_ref_in[i] = h_ref_in
        self.pos += 1

    def compute_returns_and_advantage(self, last_values: np.ndarray, dones: np.ndarray) -> None:
        last_gae = np.zeros(self.n_envs, dtype=np.float32)
        for step in reversed(range(self.n_steps)):
            if step == self.n_steps - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            delta = self.rewards[step] + self.gamma * next_values * next_non_terminal - self.values[step]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            self.advantages[step] = last_gae
        self.returns = self.advantages + self.values

    def get_chunks(self, seq_len: int, batch_chunks: int) -> Generator[SequenceBatch, None, None]:
        """(n_steps, n_envs) seritlerini seq_len adimlik bloklara keser ve blok bazinda karistirir."""
        usable = (self.n_steps // seq_len) * seq_len
        n_blocks = usable // seq_len
        total_chunks = n_blocks * self.n_envs

        def _reshape_chunks(arr: np.ndarray) -> np.ndarray:
            # (n_blocks * seq_len, n_envs, ...) -> (n_envs * n_blocks, seq_len, ...)
            trimmed = arr[:usable]
            rest = trimmed.shape[2:]
            reshaped = trimmed.reshape(n_blocks, seq_len, self.n_envs, *rest)
            return np.transpose(reshaped, (2, 0, 1, *range(3, 3 + len(rest)))).reshape(total_chunks, seq_len, *rest)

        c_obs = _reshape_chunks(self.obs)
        c_state = _reshape_chunks(self.state)
        c_act = _reshape_chunks(self.actions)
        c_logp = _reshape_chunks(self.log_probs)
        c_adv = _reshape_chunks(self.advantages)
        c_ret = _reshape_chunks(self.returns)
        c_ep = _reshape_chunks(self.episode_starts)
        c_h = _reshape_chunks(self.h_in)[:, 0, :]         # her seridin 0. adimindaki baslangic h_in
        c_href = _reshape_chunks(self.h_ref_in)[:, 0, :]

        perm = np.random.permutation(total_chunks)
        step = max(1, int(batch_chunks))
        for start in range(0, total_chunks, step):
            idx = perm[start : start + step]
            dev = self.device
            yield SequenceBatch(
                obs=torch.as_tensor(c_obs[idx], device=dev),
                state=torch.as_tensor(c_state[idx], device=dev),
                actions=torch.as_tensor(c_act[idx], device=dev, dtype=torch.long),
                old_log_prob=torch.as_tensor(c_logp[idx].reshape(-1), device=dev),
                advantages=torch.as_tensor(c_adv[idx].reshape(-1), device=dev),
                returns=torch.as_tensor(c_ret[idx].reshape(-1), device=dev),
                episode_starts=torch.as_tensor(c_ep[idx], device=dev),
                h_init=torch.as_tensor(c_h[idx], device=dev).unsqueeze(0).contiguous(),
                h_ref_init=torch.as_tensor(c_href[idx], device=dev).unsqueeze(0).contiguous(),
            )


class RecurrentKLAsymmetricPPO(PPO):
    """GRU(128) + Asimetrik Kritik + 32-adim sekansli BPTT + KL-capali PPO."""

    def __init__(
        self,
        policy=RecurrentAsymmetricPolicy,
        env=None,
        *,
        bc_policy: RecurrentAsymmetricPolicy | None = None,
        kl_beta_start: float = 0.06,
        kl_beta_min: float = 0.00,
        kl_decay_steps: int = 500_000,
        seq_len: int = 32,
        **kwargs,
    ):
        self.seq_len = max(1, int(seq_len))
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
        self._seq_buffer: SequenceRolloutBuffer | None = None
        self._last_h: torch.Tensor | None = None
        self._last_h_ref: torch.Tensor | None = None
        super().__init__(policy, env, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        obs_space = self.observation_space
        is_dict = isinstance(obs_space, dict) or hasattr(obs_space, "spaces")
        obs_dim = int(obs_space["obs"].shape[0]) if is_dict else int(obs_space.shape[0])
        state_dim = int(obs_space["state"].shape[0]) if (is_dict and "state" in obs_space.spaces) else obs_dim
        self._seq_buffer = SequenceRolloutBuffer(
            n_steps=self.n_steps,
            n_envs=self.n_envs,
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=len(self.action_space.nvec),
            gru_hidden_size=self.policy.gru_hidden_size,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=self.device,
        )
        self._last_h = self.policy.init_hidden(self.n_envs, self.device)
        self._last_h_ref = self.policy.init_hidden(self.n_envs, self.device)

    @staticmethod
    def _unpack_obs(obs_batch) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(obs_batch, dict):
            return np.asarray(obs_batch["obs"], dtype=np.float32), np.asarray(obs_batch["state"], dtype=np.float32)
        arr = np.asarray(obs_batch, dtype=np.float32)
        return arr, arr

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer,
        n_rollout_steps: int,
    ) -> bool:
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        self._seq_buffer.reset()
        callback.on_rollout_start()

        if self._last_h is None or self._last_h.shape[1] != self.n_envs:
            self._last_h = self.policy.init_hidden(self.n_envs, self.device)
            self._last_h_ref = self.policy.init_hidden(self.n_envs, self.device)

        for _ in range(n_rollout_steps):
            obs_np, state_np = self._unpack_obs(self._last_obs)
            ep_starts = np.asarray(self._last_episode_starts, dtype=np.float32)
            ep_t = torch.as_tensor(ep_starts, device=self.device)

            # Bolum basinda gizli durumlari sifirla ve buffer'a giris h_in olarak kaydet
            keep = (1.0 - ep_t).view(1, self.n_envs, 1)
            h_in = self._last_h * keep
            h_ref_in = self._last_h_ref * keep

            obs_dict_t = {
                "obs": torch.as_tensor(obs_np, device=self.device),
                "state": torch.as_tensor(state_np, device=self.device),
            }
            with torch.no_grad():
                actions_t, values_t, log_probs_t, h_next = self.policy.forward_step(obs_dict_t, h_in, episode_starts=None)
                if self.bc_policy is not None:
                    _, h_ref_next = self.bc_policy.actor_sequence_distribution(obs_dict_t["obs"].unsqueeze(1), h_ref_in, None)
                else:
                    h_ref_next = h_ref_in

            actions_np = actions_t.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions_np)
            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._seq_buffer.add(
                obs=obs_np,
                state=state_np,
                actions=actions_np,
                rewards=rewards,
                episode_starts=ep_starts,
                values=values_t.flatten().cpu().numpy(),
                log_probs=log_probs_t.cpu().numpy(),
                h_in=h_in.squeeze(0).cpu().numpy(),
                h_ref_in=h_ref_in.squeeze(0).cpu().numpy(),
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
            self._last_h = h_next
            self._last_h_ref = h_ref_next

        with torch.no_grad():
            _, last_state_np = self._unpack_obs(self._last_obs)
            last_values = self.policy.predict_values_from_state(
                torch.as_tensor(last_state_np, device=self.device)
            ).flatten().cpu().numpy()
        self._seq_buffer.compute_returns_and_advantage(last_values=last_values, dones=dones)
        callback.on_rollout_end()
        return True

    def _kl_to_bc_sequence(self, batch: SequenceBatch) -> torch.Tensor:
        if self.bc_policy is None or self.current_kl_beta <= 0.0:
            return torch.zeros((), device=self.device)
        cur_dist, _ = self.policy.actor_sequence_distribution(batch.obs, batch.h_init, batch.episode_starts)
        with torch.no_grad():
            ref_dist, _ = self.bc_policy.actor_sequence_distribution(batch.obs, batch.h_ref_init, batch.episode_starts)
        kl_heads = [torch.distributions.kl_divergence(c, r) for c, r in zip(cur_dist.distribution, ref_dist.distribution)]
        return (kl_heads[0] + 0.15 * kl_heads[1] + 0.05 * kl_heads[2]).mean()

    def train(self) -> None:
        if self.bc_policy is not None:
            frac = max(0.0, 1.0 - self.num_timesteps / self.kl_decay_steps)
            self.current_kl_beta = self.kl_beta_min + (self.kl_beta_start - self.kl_beta_min) * frac
        else:
            self.current_kl_beta = 0.0

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        batch_chunks = max(1, self.batch_size // self.seq_len)

        kl_vals, pg_vals, vf_vals, clip_vals, akl_vals = [], [], [], [], []
        for _ in range(self.n_epochs):
            for batch in self._seq_buffer.get_chunks(self.seq_len, batch_chunks):
                values, log_prob, entropy = self.policy.evaluate_sequence(
                    batch.obs, batch.state, batch.actions, batch.h_init, batch.episode_starts
                )
                advantages = batch.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                log_ratio = log_prob - batch.old_log_prob
                ratio = torch.exp(log_ratio)
                policy_loss = -torch.min(
                    advantages * ratio,
                    advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range),
                ).mean()
                value_loss = F.mse_loss(batch.returns, values)
                entropy_loss = -torch.mean(entropy)
                kl_term = self._kl_to_bc_sequence(batch)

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

        y_pred = self._seq_buffer.values.flatten()
        y_true = self._seq_buffer.returns.flatten()
        var_y = float(np.var(y_true))
        self.last_explained_variance = float(1.0 - np.var(y_true - y_pred) / var_y) if var_y > 1e-8 else 0.0
