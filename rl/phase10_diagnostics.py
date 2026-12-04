"""Optional PPO diagnostics, independent of the historical training implementation.

The inputs must correspond to the same stored states and actions. Approximate
KL uses mean(exp(log_ratio) - 1 - log_ratio), an estimator of KL(old || new).
Explained variance is undefined for constant returns and is reported as None.
"""
import math

import torch


def ppo_diagnostics(old_log_probs, new_log_probs, advantages, returns, values,
                    entropy, learning_rate, clip_epsilon):
    tensors = [torch.as_tensor(x, dtype=torch.float64).flatten() for x in
               (old_log_probs, new_log_probs, advantages, returns, values, entropy)]
    if not tensors[0].numel() or any(x.shape != tensors[0].shape for x in tensors):
        raise ValueError("diagnostic arrays must be nonempty and have identical shapes")
    if any(not torch.isfinite(x).all() for x in tensors):
        raise ValueError("diagnostic arrays must be finite")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not 0 < clip_epsilon < 1:
        raise ValueError("invalid learning rate or clip epsilon")
    old, new, adv, target, prediction, ent = tensors
    log_ratio = new - old
    ratios = log_ratio.exp()
    if not torch.isfinite(ratios).all():
        raise ValueError("probability ratios overflowed")
    variance = target.var(unbiased=False)
    explained = None if variance == 0 else float(
        1 - (target - prediction).var(unbiased=False) / variance
    )
    return {
        "approx_kl_old_new": float((ratios - 1 - log_ratio).mean()),
        "clip_fraction": float(((ratios - 1).abs() > clip_epsilon).double().mean()),
        "ratio_mean": float(ratios.mean()),
        "ratio_min": float(ratios.min()),
        "ratio_max": float(ratios.max()),
        "ratio_p05": float(torch.quantile(ratios, 0.05)),
        "ratio_p50": float(torch.quantile(ratios, 0.50)),
        "ratio_p95": float(torch.quantile(ratios, 0.95)),
        "advantage_mean": float(adv.mean()),
        "advantage_std": float(adv.std(unbiased=False)),
        "advantage_min": float(adv.min()),
        "advantage_max": float(adv.max()),
        "explained_variance": explained,
        "entropy_mean": float(ent.mean()),
        "learning_rate": float(learning_rate),
    }


def evaluate_rollout_diagnostics(agent, buffer, bootstrap_value=0.0):
    """Evaluate one fixed rollout under current weights without optimizer steps.

    Call before and after updates on the same buffer, and record both snapshots.
    No diagnostic can recover unrecorded Phase 9 intermediate update states.
    """
    advantages, returns = buffer.compute_returns_and_advantages(
        agent.config.gamma, agent.config.gae_lambda, bootstrap_value
    )
    logs, values, entropies = [], [], []
    with torch.no_grad():
        for transition in buffer.transitions:
            log, value, entropy = agent.network.evaluate_actions(
                transition.candidate_features, transition.global_features,
                transition.action_index,
            )
            logs.append(float(log))
            values.append(float(value))
            entropies.append(float(entropy))
    rates = {group["lr"] for group in agent.optimizer.param_groups}
    if len(rates) != 1:
        raise ValueError("multiple optimizer learning rates are unsupported")
    return ppo_diagnostics(
        [t.log_prob for t in buffer.transitions], logs, advantages, returns, values,
        entropies, rates.pop(), agent.config.clip_eps,
    )
