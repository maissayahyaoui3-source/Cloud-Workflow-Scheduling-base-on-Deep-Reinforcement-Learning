"""Phase 8, Task 7 -- Rollout storage for variable-size candidate sets.

Each transition stores the EXACT candidate feature tensor and global feature
tensor used when the action was sampled, plus the sampled action index, the
log-probability under the sampling policy, the value estimate, the reward,
and the termination/truncation flags. Because the number of candidates
varies per transition, transitions are kept as a flat Python list (no
padding/batching across transitions) -- PPO updates iterate transition by
transition, which is correct (not an approximation) for this variable-size
action setting and is documented in ppo_agent.py.
"""

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class Transition:
    candidate_features: torch.Tensor  # (N, feature_dim)
    global_features: torch.Tensor  # (global_dim,)
    action_index: int
    log_prob: float
    value: float
    reward: float
    terminated: bool
    truncated: bool


@dataclass
class RolloutBuffer:
    transitions: List[Transition] = field(default_factory=list)

    def add(self, transition: Transition):
        self.transitions.append(transition)

    def clear(self):
        self.transitions = []

    def __len__(self):
        return len(self.transitions)

    def compute_returns_and_advantages(self, gamma: float, lam: float, bootstrap_value: float = 0.0):
        """Generalized Advantage Estimation (GAE-lambda), computed backward
        over the stored transitions of ONE episode (this buffer is cleared
        and refilled per rollout in the smoke-training script, one episode
        at a time, so there is no cross-episode leakage in the backward
        pass). ``terminated`` transitions bootstrap with value 0 (true
        episode end); ``truncated`` transitions bootstrap with the critic's
        own value estimate of the (unseen) next state, approximated here by
        ``bootstrap_value`` (0.0 by default for the smoke test, documented
        as an approximation since the env does not expose a next-observation
        value call after truncation in this initial implementation)."""
        advantages = [0.0] * len(self.transitions)
        returns = [0.0] * len(self.transitions)
        next_value = bootstrap_value
        next_advantage = 0.0
        for i in reversed(range(len(self.transitions))):
            t = self.transitions[i]
            non_terminal = 0.0 if t.terminated else 1.0
            delta = t.reward + gamma * next_value * non_terminal - t.value
            advantages[i] = delta + gamma * lam * non_terminal * next_advantage
            next_advantage = advantages[i]
            next_value = t.value
            returns[i] = advantages[i] + t.value
        return advantages, returns
