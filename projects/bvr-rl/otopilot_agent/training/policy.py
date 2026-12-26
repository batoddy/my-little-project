"""Tetik maskeli PPO politikası: gözlemdeki mask_observation_index < 0.5 iken "at" logit'ini maskeler.
Tetik kilitliyken (WEZ dışı, radar gimbal dışı, füze yok ya da salvo bekleme süresi dolmamış):
  P(at) = 0, log_prob(atma) = 0, entropy(ateş) = 0.
Kilitli adımlarda ateş kafasına sahte gradyan ve entropi akmaz; eğitim ve sınavda aynı maske uygulanır.
Entropi teşviki: manevra kafasının entropisi + fire_entropy_scale × ateş kafasının entropisi (train.yaml, create_model
atar). Küçük katsayı ateş olasılığının keskinleşmesine izin verir. Keskinleşmeyi asıl ardışık onay zorlar
(common.yaml fire_confirm_steps): art arda "at" gerektiği için ılık P(at) eğitimde de atmaz (env/actions.py).

masked_logit_index ve mask_observation_index "at" seçeneğinin ve onu açan gözlem girdisinin yerleridir; varsayılan
bugünkü gözlem sürümüne göredir. Eski sürümle eğitilmiş bir model oynatılırken bridge/controllers.py bu ikisini o
sürümün yerleriyle atar. Bu sınıfın yolu (otopilot_agent.training.policy.MaskedActorCriticPolicy) kayıtlı modellere
yazılıdır: taşınmamalı (taşınırsa eski modeller açılmaz)."""
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from otopilot_agent.env.actions import FIRE_LOGIT_INDEX
from otopilot_agent.env.observation import CAN_FIRE_INDEX

MASK_LOGIT_VALUE = -1e8


class MaskedActorCriticPolicy(ActorCriticPolicy):
    masked_logit_index = FIRE_LOGIT_INDEX    # "at" logit'inin yeri; controllers.py eski sürüm modelinde değiştirir
    mask_observation_index = CAN_FIRE_INDEX  # "at"ı açan gözlem girdisi (>= 0.5 açık); aynı şekilde değiştirilebilir
    throttle_entropy_scale = 1.0             # itki kafasının entropisinin çarpanı; create_model aşamanın ayarından atar
    fire_entropy_scale = 1.0                 # ateş kafasının entropisinin çarpanı; create_model aşamanın train.yaml'ından atar

    def _masked_distribution(self, obs, latent_pi):
        index = self.masked_logit_index
        raw_logits = self.action_net(latent_pi)
        is_locked = (obs[:, self.mask_observation_index] < 0.5)
        masked_fire_logit = torch.where(is_locked, raw_logits.new_full((raw_logits.shape[0],), MASK_LOGIT_VALUE),
                                        raw_logits[:, index])
        logits = torch.cat([raw_logits[:, :index], masked_fire_logit.unsqueeze(1), raw_logits[:, index + 1:]], dim=1)
        return self.action_dist.proba_distribution(action_logits=logits)

    def _latents(self, obs):
        features = self.extract_features(obs)
        if (self.share_features_extractor):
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
        entropy = (maneuver_entropy
                   + self.throttle_entropy_scale * throttle_entropy
                   + self.fire_entropy_scale * fire_entropy)
        return values, log_prob, entropy

    def get_distribution(self, obs):
        features = super().extract_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self._masked_distribution(obs, latent_pi)
