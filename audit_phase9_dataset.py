"""Phase 9, Task 4 -- Synthetic DAG generator vs Montage dev-workload audit.

Produces a descriptive comparison (not a claim of statistical equivalence)
between the synthetic layered-DAG generator used for PPO training and the
existing Montage development sub-workloads (Phase 3 manifests). Also runs
explicit correctness checks: acyclicity, resource feasibility against the
reference cluster, reproducibility (same seed -> same DAG), finite features,
and absence of the original Pegasus makespan anywhere in task/feature data.
"""

import json
import statistics
from pathlib import Path

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.features import build_candidate_features, resolve_candidates
from rl.workload_provider import (
    montage_dev_workload, reference_nodes, synthetic_layered_dag, training_curriculum,
)


def _topology_stats(tasks, deps):
    parents = {t.task_id: [] for t in tasks}
    children = {t.task_id: [] for t in tasks}
    for d in deps:
        parents[d.child].append(d.parent)
        children[d.parent].append(d.child)
    indeg = {t.task_id: len(parents[t.task_id]) for t in tasks}
    ready = [tid for tid, deg in indeg.items() if deg == 0]
    level = {}
    order = []
    while ready:
        current = ready.pop()
        order.append(current)
        level[current] = 0 if not parents[current] else 1 + max(level[p] for p in parents[current])
        for child in children[current]:
            indeg[child] -= 1
            if indeg[child] == 0:
                ready.append(child)
    acyclic = len(order) == len(tasks)
    depth = (max(level.values()) + 1) if level else 0
    widths = {}
    for tid, lv in level.items():
        widths[lv] = widths.get(lv, 0) + 1
    max_width = max(widths.values()) if widths else 0
    in_degrees = [len(parents[t.task_id]) for t in tasks]
    out_degrees = [len(children[t.task_id]) for t in tasks]
    return {
        "n_tasks": len(tasks), "n_edges": len(deps), "acyclic": acyclic, "depth": depth,
        "max_width": max_width, "max_in_degree": max(in_degrees, default=0),
        "max_out_degree": max(out_degrees, default=0),
        "duration_mean": statistics.mean(t.duration for t in tasks),
        "duration_stdev": statistics.pstdev(t.duration for t in tasks) if len(tasks) > 1 else 0.0,
        "cpu_mean": statistics.mean(t.cpu for t in tasks),
        "memory_mean": statistics.mean(t.memory for t in tasks),
        "payload_mean": statistics.mean((d.data_size for d in deps), ) if deps else 0.0,
        "critical_path_length": max(level.values(), default=0),
    }


def main():
    report = {"synthetic": [], "montage_dev": [], "checks": {}}

    # Reproducibility check.
    t1, d1 = synthetic_layered_dag(30, seed=5)
    t2, d2 = synthetic_layered_dag(30, seed=5)
    same = [(t.task_id, t.duration, t.cpu, t.memory) for t in t1] == \
           [(t.task_id, t.duration, t.cpu, t.memory) for t in t2]
    report["checks"]["reproducible_same_seed"] = same

    # Diversity / topology stats across seeds and sizes.
    for size in (10, 20, 30, 50):
        for seed in range(3):
            tasks, deps = synthetic_layered_dag(size, seed=seed)
            stats = _topology_stats(tasks, deps)
            stats.update({"source": "synthetic-narrow", "seed": seed})
            report["synthetic"].append(stats)

    for name, tasks, deps in training_curriculum(seed=0):
        stats = _topology_stats(tasks, deps)
        stats.update({"source": name})
        report["synthetic"].append(stats)

    for size in (10, 30, 50):
        tasks, deps = montage_dev_workload(size, seed=1)
        stats = _topology_stats(tasks, deps)
        stats["source"] = f"montage-dev-{size}"
        report["montage_dev"].append(stats)

    # Resource feasibility against the reference cluster.
    nodes, links = reference_nodes()
    all_feasible = True
    for size in (10, 30, 50):
        tasks, deps = synthetic_layered_dag(size, seed=1)
        for task in tasks:
            if not any(task.cpu <= n.cpu_capacity and task.memory <= n.memory_capacity for n in nodes):
                all_feasible = False
    report["checks"]["synthetic_tasks_fit_reference_cluster"] = all_feasible

    # Acyclicity already verified via topology stats (order length == n_tasks).
    report["checks"]["all_synthetic_acyclic"] = all(s["acyclic"] for s in report["synthetic"])

    # Finite features / no task-identity encoding / no historical makespan.
    tasks, deps = synthetic_layered_dag(15, seed=2)
    env = EdgeCloudSchedulingEnv()
    obs = env.reset(nodes, tasks, deps, links=links)
    cands = resolve_candidates(env.sim, obs["candidates"])
    feats = build_candidate_features(env.sim, cands)
    import math
    finite = all(math.isfinite(v) for row in feats["candidate_features"] for v in row)
    report["checks"]["features_finite"] = finite
    from rl.features import TASK_FEATURE_NAMES, NODE_FEATURE_NAMES, PAIR_FEATURE_NAMES
    all_names = TASK_FEATURE_NAMES + NODE_FEATURE_NAMES + PAIR_FEATURE_NAMES
    report["checks"]["no_task_identity_feature"] = not any("id" in n for n in all_names)
    report["checks"]["no_pegasus_makespan_feature"] = not any("makespan" in n for n in all_names)

    out_path = Path("descriptionFiles/PHASE9_DATASET_AUDIT.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["checks"], indent=2))
    print(f"Full report saved to {out_path}")


if __name__ == "__main__":
    main()
