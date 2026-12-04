"""Phase 8, Task 4/5 -- Masked, variable-size Actor-Critic for task-node
co-scheduling.

Architecture (Task 5):
  - Shared pair encoder: MLP(feature_dim + global_dim -> 64 -> 64) applied
    identically to every candidate (task, node) pair, concatenated with the
    (broadcast) global feature vector. Same weights regardless of how many
    candidates exist in a given decision epoch (Task 4: no per-task-ID
    network, no task-identity memorization feature).
  - Actor head: Linear(64 -> 1) producing one scalar logit per candidate.
    Logits are combined into a single masked Categorical distribution: with
    N candidates generated, the mask is all-ones over exactly those N
    entries (invalid pairs are never present in the candidate list in the
    first place -- see Envs/edge_cloud_rl_env.py -- so masking here only
    guards padded batch entries during PPO updates).
  - Critic head: mean-pools the candidate embeddings (permutation-invariant,
    variable-size pooling) and concatenates the global features, then
    MLP(64 + global_dim -> 64 -> 1) to estimate state value. If a decision
    epoch has zero candidates (terminal state), the critic uses a
    zero-embedding fallback.

Activation: ReLU. Hidden size: 64 (documented small initial size, Task 5).
"""

from typing import List, Optional

import torch
import torch.nn as nn
from torch.distributions import Categorical

HIDDEN_DIM = 64


class ActorCritic(nn.Module):
    def __init__(self, feature_dim: int, global_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.feature_dim = feature_dim
        self.global_dim = global_dim
        self.hidden_dim = hidden_dim
        in_dim = feature_dim + global_dim
        self.pair_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden_dim, 1)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim + global_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _encode(self, candidate_features: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        # candidate_features: (N, feature_dim); global_features: (global_dim,)
        n = candidate_features.shape[0]
        global_broadcast = global_features.unsqueeze(0).expand(n, -1)
        x = torch.cat([candidate_features, global_broadcast], dim=-1)
        return self.pair_encoder(x)  # (N, hidden_dim)

    def forward(self, candidate_features: torch.Tensor, global_features: torch.Tensor):
        """Returns (logits [N], value [scalar])."""
        if candidate_features.shape[0] == 0:
            value = self.critic_head(
                torch.cat([torch.zeros(self.hidden_dim), global_features])
            )
            return torch.zeros(0), value.squeeze(-1)
        embeddings = self._encode(candidate_features, global_features)
        logits = self.actor_head(embeddings).squeeze(-1)  # (N,)
        pooled = embeddings.mean(dim=0)  # permutation-invariant pooling
        value = self.critic_head(torch.cat([pooled, global_features])).squeeze(-1)
        return logits, value

    def act(self, candidate_features: torch.Tensor, global_features: torch.Tensor,
             deterministic: bool = False):
        """Returns (action_index, log_prob, value). Raises if there are no
        candidates (callers must handle terminal/empty states themselves;
        softmax is never applied to an all-masked/empty vector)."""
        logits, value = self.forward(candidate_features, global_features)
        if logits.shape[0] == 0:
            raise ValueError("act() called with an empty candidate set")
        dist = Categorical(logits=logits)
        if deterministic:
            # Deterministic tie-breaking (Task 4): argmax, ties broken by the
            # first (lowest-index) maximal logit, which is Python/torch's
            # stable argmax behavior.
            action = torch.argmax(logits)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), log_prob, value

    def evaluate_actions(self, candidate_features: torch.Tensor, global_features: torch.Tensor,
                          action_index: int):
        """Recomputes (log_prob, value, entropy) for a PREVIOUSLY sampled
        action, given the EXACT candidate feature tensor stored at sampling
        time (Task 7 correctness requirement: candidate ordering/content must
        not be regenerated from a possibly-changed simulator state)."""
        logits, value = self.forward(candidate_features, global_features)
        dist = Categorical(logits=logits)
        action = torch.tensor(action_index)
        return dist.log_prob(action), value, dist.entropy()

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
