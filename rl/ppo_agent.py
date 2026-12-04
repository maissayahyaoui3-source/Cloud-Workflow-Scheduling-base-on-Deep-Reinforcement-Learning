"""Phase 8, Task 7 -- PPO agent compatible with variable-size masked action
distributions.

Implemented equations (each mapped to the corresponding code location):

  1. GAE-lambda advantage:          A_t = delta_t + (gamma*lambda) * A_{t+1}
                                     delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)
     -> rl/rollout_buffer.py: RolloutBuffer.compute_returns_and_advantages

  2. PPO clipped surrogate objective:
       r_t(theta) = exp(log pi_theta(a_t|s_t) - log pi_theta_old(a_t|s_t))
       L^CLIP = E[min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)]
     -> PPOAgent.update, variable `policy_loss`

  3. Value function loss:            L^V = E[(V_theta(s_t) - R_t)^2]
     -> PPOAgent.update, variable `value_loss`

  4. Entropy bonus:                  L^S = E[H(pi_theta(.|s_t))]
     -> PPOAgent.update, variable `entropy_loss` (subtracted, i.e. encourages
        exploration)

  5. Total loss:  L = L^CLIP_neg + c1 * L^V - c2 * L^S   (minimized)
     -> PPOAgent.update, variable `loss`

Because every transition has its own candidate set size, updates are
performed per-transition (a Python loop over the rollout), not via a single
batched matrix multiply; this is the most natural and least error-prone way
to guarantee that `evaluate_actions` reuses the EXACT stored candidate
tensor for each transition (Task 7 correctness requirement), at the cost of
some computational efficiency -- acceptable for the smoke-scale workloads of
this phase and documented as a scalability limitation for Phase 9.
"""

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

from rl.actor_critic import ActorCritic
from rl.rollout_buffer import RolloutBuffer


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    normalize_advantages: bool = True


class PPOAgent:
    def __init__(self, feature_dim: int, global_dim: int, config: PPOConfig = None, seed: int = 0):
        self.config = config or PPOConfig()
        torch.manual_seed(seed)
        self.network = ActorCritic(feature_dim, global_dim)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)

    def act(self, candidate_features, global_features, deterministic: bool = False):
        with torch.no_grad():
            return self.network.act(candidate_features, global_features, deterministic)

    def value_of(self, candidate_features, global_features) -> float:
        """Critic-only value estimate of an observation, used to bootstrap
        GAE after external truncation (Task 2, case 3). If
        ``candidate_features`` has zero rows (no observed-feasible action
        remains), the Critic's documented zero-embedding fallback applies
        and the correct bootstrap is exactly 0.0, not an approximation."""
        with torch.no_grad():
            _, value = self.network.forward(candidate_features, global_features)
            return float(value.item())

    def update(
        self,
        buffer: RolloutBuffer,
        bootstrap_value: float = 0.0,
        complete_episodes: int = 1,
    ) -> dict:
        cfg = self.config
        if not buffer.transitions:
            raise ValueError("PPO update requires at least one rollout transition")
        if complete_episodes < 0:
            raise ValueError("complete_episodes must be non-negative")
        advantages, returns = buffer.compute_returns_and_advantages(
            cfg.gamma, cfg.gae_lambda, bootstrap_value
        )
        advantages_t = torch.tensor(advantages, dtype=torch.float32)
        if cfg.normalize_advantages and advantages_t.numel() > 1:
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        returns_t = torch.tensor(returns, dtype=torch.float32)

        policy_losses, value_losses, entropies = [], [], []
        approximate_kls, clip_fractions, grad_norms = [], [], []
        for _ in range(cfg.update_epochs):
            for i, transition in enumerate(buffer.transitions):
                log_prob, value, entropy = self.network.evaluate_actions(
                    transition.candidate_features, transition.global_features, transition.action_index
                )
                log_ratio = log_prob - transition.log_prob
                ratio = torch.exp(log_ratio)
                adv = advantages_t[i]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2)
                value_loss = (value - returns_t[i]) ** 2
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropies.append(float(entropy.detach()))
                approximate_kls.append(float((ratio - 1.0 - log_ratio).detach()))
                clip_fractions.append(float((torch.abs(ratio - 1.0) > cfg.clip_eps).float()))
                grad_norms.append(float(grad_norm))

        return {
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss": sum(value_losses) / len(value_losses),
            "entropy": sum(entropies) / len(entropies),
            "approx_kl": sum(approximate_kls) / len(approximate_kls),
            "clip_fraction": sum(clip_fractions) / len(clip_fractions),
            "grad_norm": sum(grad_norms) / len(grad_norms),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "rollout_transitions": len(buffer.transitions),
            "complete_episodes": complete_episodes,
        }

    def save(self, path: str):
        import random

        torch.save({
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "feature_dim": self.network.feature_dim,
            "global_dim": self.network.global_dim,
            "torch_rng_state": torch.random.get_rng_state(),
            "python_rng_state": repr(random.getstate()),
        }, path)

    @classmethod
    def load(
        cls, path: str, config: PPOConfig = None, seed: int = 0,
        restore_rng: bool = False,
    ) -> "PPOAgent":
        import ast
        import random

        checkpoint = torch.load(path, weights_only=True)
        agent = cls(checkpoint["feature_dim"], checkpoint["global_dim"], config, seed)
        agent.network.load_state_dict(checkpoint["model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if restore_rng:
            if "torch_rng_state" not in checkpoint or "python_rng_state" not in checkpoint:
                raise ValueError("Checkpoint does not contain restorable RNG states")
            torch.random.set_rng_state(checkpoint["torch_rng_state"])
            random.setstate(ast.literal_eval(checkpoint["python_rng_state"]))
        return agent
