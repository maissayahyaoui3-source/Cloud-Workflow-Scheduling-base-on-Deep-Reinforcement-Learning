"""Re-evaluate historical checkpoints on the original Phase 9 validation set."""
import csv
import argparse
import math
from pathlib import Path

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.ppo_agent import PPOAgent
from train_full_ppo import (_ppo_act_fn, build_validation_set, evaluate_policy_on_validation)
from rl.workload_provider import reference_nodes
import json


def main(root):
    nodes, links = reference_nodes()
    workloads = build_validation_set()
    env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission", max_decisions=5000)
    rows = []
    for seed in (1234, 2345, 3456):
        source = Path("results/ppo_training") / f"seed_{seed}"
        metadata = json.loads((source / "run_metadata.json").read_text(encoding="utf-8"))
        validations = json.loads((source / "validation_log.json").read_text(encoding="utf-8"))
        for label in ("best", "last"):
            episode = metadata["best_episode"] if label == "best" else validations[-1]["after_episode"]
            historical = next(entry for entry in validations if entry["after_episode"] == episode)
            agent = PPOAgent.load(str(source / "checkpoints" / f"{label}.pt"))
            current = evaluate_policy_on_validation(env, nodes, links, workloads, _ppo_act_fn(agent))
            original = {item["workload"]: item for item in historical["per_workload"]}
            if len(current) != len(original):
                raise ValueError("Historical workload count does not match reconstructed set")
            for item in current:
                previous = original[item["workload"]]
                matches = (item["completed"] == previous["completed"] and
                           math.isclose(item["makespan"], previous["makespan"], rel_tol=1e-9, abs_tol=1e-9))
                rows.append({"seed": seed, "checkpoint": label, "episode_count": episode + 1,
                             "workload": item["workload"], "historical_makespan": previous["makespan"],
                             "recomputed_makespan": item["makespan"], "matches": matches})
    with (root / "phase9_checkpoint_reproduction.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reproduced {sum(r['matches'] for r in rows)}/{len(rows)} historical checkpoint cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase10_diagnostics"))
    main(parser.parse_args().output)
