"""Phase 8, Task 9 -- Baseline policy adapters over EdgeCloudSchedulingEnv.

Each adapter selects, at every decision epoch, one index into the current
``get_candidate_actions()`` list, using the SAME selection rule as the
corresponding historical policy in ``Envs/edge_cloud_simulator.py``. This
lets every existing heuristic run through the exact same step-by-step RL
environment used for PPO, so comparisons share identical workloads,
resources, network conditions and observation assumptions (Task 9). The
historical policy *definitions* are not changed anywhere; only an equivalent
decision rule is re-expressed against the env's candidate list.
"""

import random
from typing import List, Tuple

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv


def fcfs_policy(env: EdgeCloudSchedulingEnv, candidates: List[Tuple[str, str]]) -> int:
    sim = env.sim
    best = min(range(len(candidates)), key=lambda i: (
        sim._task_order[candidates[i][0]], candidates[i][1]
    ))
    return best


def sjf_policy(env: EdgeCloudSchedulingEnv, candidates: List[Tuple[str, str]]) -> int:
    sim = env.sim
    best = min(range(len(candidates)), key=lambda i: (
        sim.tasks[candidates[i][0]].duration, sim._task_order[candidates[i][0]], candidates[i][1]
    ))
    return best


def _estimated_finish(sim, task_id, node_id):
    task = sim.tasks[task_id]
    transfer_ready = max(
        (
            sim._finish_times[dep.parent] + sim._transfer_delay(
                sim.placements[dep.parent], node_id, dep.data_size
            )
            for dep in sim.parents[task_id]
        ),
        default=sim.time,
    )
    return (
        max(sim.time, transfer_ready) + task.duration / sim.nodes[node_id].spec.speed,
        sim._task_order[task_id], node_id,
    )


def joint_min_finish_policy(env: EdgeCloudSchedulingEnv, candidates: List[Tuple[str, str]]) -> int:
    sim = env.sim
    return min(range(len(candidates)), key=lambda i: _estimated_finish(sim, *candidates[i]))


def independent_fcfs_min_finish_policy(env: EdgeCloudSchedulingEnv, candidates) -> int:
    sim = env.sim
    chosen_task_id = min(
        {tid for tid, _ in candidates}, key=lambda tid: sim._task_order[tid]
    )
    indices = [i for i, (tid, _) in enumerate(candidates) if tid == chosen_task_id]
    return min(indices, key=lambda i: _estimated_finish(sim, *candidates[i]))


def independent_sjf_min_finish_policy(env: EdgeCloudSchedulingEnv, candidates) -> int:
    sim = env.sim
    chosen_task_id = min(
        {tid for tid, _ in candidates},
        key=lambda tid: (sim.tasks[tid].duration, sim._task_order[tid]),
    )
    indices = [i for i, (tid, _) in enumerate(candidates) if tid == chosen_task_id]
    return min(indices, key=lambda i: _estimated_finish(sim, *candidates[i]))


def random_feasible_policy_factory(seed: int):
    """Documented-seed random feasible task-node selection (Task 9)."""
    rng = random.Random(seed)

    def _policy(env: EdgeCloudSchedulingEnv, candidates):
        return rng.randrange(len(candidates))

    return _policy


BASELINE_POLICIES = {
    "fcfs": fcfs_policy,
    "sjf": sjf_policy,
    "independent_fcfs_min_finish": independent_fcfs_min_finish_policy,
    "independent_sjf_min_finish": independent_sjf_min_finish_policy,
    "joint_min_finish": joint_min_finish_policy,
}


def run_baseline_episode(env: EdgeCloudSchedulingEnv, nodes, tasks, dependencies, links,
                          policy_fn, observation_delay: float = 0.0, max_decisions=None):
    obs = env.reset(nodes, tasks, dependencies, links=links, observation_delay=observation_delay)
    while not obs["done"]:
        action = policy_fn(env, obs["candidates"])
        result = env.step(action)
        obs = result.observation
    return env.metrics()
