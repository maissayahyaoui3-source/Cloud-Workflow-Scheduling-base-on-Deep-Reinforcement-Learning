"""Phase 8, Task 12 -- Evaluation script: load a trained checkpoint and run
one or more complete deterministic evaluation episodes.

This script performs a technical functional check only (Task 11: "a trained
checkpoint can execute a complete evaluation episode"); it is NOT the final
scientific comparison against baseline policies (deferred to Phase 9).
"""

import argparse
import json
from pathlib import Path

import torch

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.features import build_candidate_features, resolve_candidates
from rl.ppo_agent import PPOAgent
from rl.workload_provider import reference_nodes, training_curriculum


def evaluate(checkpoint_path: str, num_episodes: int, seed: int):
    agent = None
    nodes, links = reference_nodes()
    episodes = training_curriculum(seed=seed)
    env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission")
    results = []
    for i in range(num_episodes):
        name, tasks, deps = episodes[i % len(episodes)]
        obs = env.reset(nodes, tasks, deps, links=links)
        if agent is None:
            feats0 = build_candidate_features(env.sim, resolve_candidates(env.sim, obs["candidates"]))
            agent = PPOAgent.load(checkpoint_path)
            assert agent.network.feature_dim == feats0["feature_dim"]
        while not obs["done"]:
            cands = resolve_candidates(env.sim, obs["candidates"])
            feats = build_candidate_features(env.sim, cands)
            cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
            gf = torch.tensor(feats["global_features"], dtype=torch.float32)
            action_idx, _, _ = agent.act(cf, gf, deterministic=True)
            result = env.step(action_idx)
            obs = result.observation
        metrics = env.metrics()
        results.append({
            "workload": name, "task_count": len(tasks),
            "makespan": metrics["makespan"],
            "success": metrics["completed_tasks"] == metrics["task_count"],
        })
        print(f"eval episode {i:02d} workload={name} "
              f"success={results[-1]['success']} makespan={metrics['makespan']:.2f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="results/ppo_smoke/checkpoint.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    results = evaluate(args.checkpoint, args.episodes, args.seed)
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))
