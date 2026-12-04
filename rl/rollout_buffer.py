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
        over the stored transitions of EXACTLY ONE episode. This buffer MUST
        contain a single episode's transitions (the caller creates a fresh
        ``RolloutBuffer`` per episode -- see ``train_edge_cloud_ppo.py``):
        GAE is never allowed to bootstrap across an episode-reset boundary.

        Three distinct end-of-episode cases (Phase 9, Task 2), all handled
        correctly by the caller choosing the right ``bootstrap_value``:

          1. Successful terminal episode (all tasks completed): the caller
             MUST pass ``bootstrap_value=0.0`` -- there is no continuation.
          2. Explicit terminal failure (workflow provably unschedulable):
             also a true terminal state -- ``bootstrap_value=0.0``.
          3. External truncation (decision-budget or step-budget limit
             reached while the workflow is still incomplete): the episode
             does not actually end from the environment's perspective, so
             the caller MUST pass the Critic's own value estimate of the
             final (post-truncation) observation as ``bootstrap_value``
             (computed by ``PPOAgent.value_of`` in ``train_edge_cloud_ppo.py``
             right after the loop exits), NOT 0.0. If the final observation
             itself has zero candidates (fully exhausted), 0.0 is the
             correct and exact bootstrap, not an approximation.

        The ``t.terminated`` flag stored per-transition only ever marks the
        single LAST transition of the sequence as the true-terminal case
        (cases 1-2); a truncated-but-not-terminated last transition uses
        ``non_terminal=1.0`` together with the externally supplied
        ``bootstrap_value`` for case 3, which is exactly the standard GAE
        truncation-bootstrap formula (Mnih et al. / Schulman et al.),
        implemented below -- not an ad hoc patch."""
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
