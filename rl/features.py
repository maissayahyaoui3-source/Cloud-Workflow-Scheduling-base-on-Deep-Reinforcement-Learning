"""Phase 8, Task 3 -- DAG-aware feature engineering.

Every feature below is computable from information legitimately available to
the scheduler: the observed CPU/memory snapshot, static node/task attributes,
and known DAG structure (parents/children/durations/payload sizes -- a
documented modeling assumption: task durations and dependency sizes are
treated as known/declared workload metadata, not measured hidden dynamic
resource state). No hidden actual dynamic resource availability and no
original recorded Pegasus makespan are used anywhere in this module.

Feature vector layout (fixed dimensionality, independent of workflow size):

  TASK_FEATURE_NAMES   (per ready task)
  NODE_FEATURE_NAMES   (per node)
  PAIR_FEATURE_NAMES   (per candidate (task, node) pair)
  GLOBAL_FEATURE_NAMES (per decision epoch)

Normalization: fixed, structural scaling (dividing by node capacities, by a
documented reference duration/payload scale, etc.) -- NOT fit on any
evaluation workload, so there is no leakage between training and evaluation
data (Task 3 requirement). All helpers clip/guard against division by zero
and non-finite values.
"""

import math
from typing import Dict, List, Tuple

TASK_FEATURE_NAMES = [
    "duration_norm", "cpu_norm", "memory_norm", "dag_level_norm",
    "num_parents_norm", "num_children_norm", "downstream_work_norm",
    "upward_rank_norm", "incoming_payload_norm",
]
NODE_FEATURE_NAMES = [
    "observed_cpu_frac", "observed_memory_frac", "cpu_capacity_norm",
    "memory_capacity_norm", "speed_norm", "is_cloud", "observation_age_norm",
]
PAIR_FEATURE_NAMES = [
    "exec_duration_norm", "comm_cost_norm", "estimated_finish_norm",
    "cpu_pressure", "memory_pressure", "tier_match",
]
GLOBAL_FEATURE_NAMES = [
    "time_norm", "fraction_completed", "num_ready_norm", "fraction_remaining",
]

_EPS = 1e-9
# Fixed, documented reference scales (not fit on any dataset): a generous
# duration/payload bound keeps ordinary Montage-derived values in [0, ~2]
# without any statistic estimated on training or evaluation workloads.
_REF_DURATION = 300.0
_REF_PAYLOAD = 5.0e7
_REF_TIME = 600.0


def _safe_div(a, b):
    return a / b if abs(b) > _EPS else 0.0


def _clip_finite(x, lo=-10.0, hi=10.0):
    if not math.isfinite(x):
        return 0.0
    return max(lo, min(hi, x))


def _dag_static_info(sim) -> Dict[str, dict]:
    """Static per-task structural quantities derived only from known DAG
    topology/durations (documented modeling assumption, see module
    docstring): level (longest path from a root), downstream remaining work
    (sum of durations of all descendants), and an upward-rank proxy
    (duration + max over children of their own upward rank), computed once
    per episode via a topological pass. These never depend on simulator time
    or actual/observed resources."""
    level = {}
    order = list(_topological_order(sim))
    for task_id in order:
        parents = sim.parents[task_id]
        level[task_id] = 0 if not parents else 1 + max(level[dep.parent] for dep in parents)
    downstream = {}
    upward_rank = {}
    for task_id in reversed(order):
        task = sim.tasks[task_id]
        children = sim.children[task_id]
        downstream[task_id] = sum(
            sim.tasks[dep.child].duration + downstream.get(dep.child, 0.0) for dep in children
        )
        upward_rank[task_id] = task.duration + max(
            (upward_rank.get(dep.child, 0.0) for dep in children), default=0.0
        )
    return {"level": level, "downstream": downstream, "upward_rank": upward_rank}


def _topological_order(sim):
    indegree = {tid: len(sim.parents[tid]) for tid in sim.tasks}
    ready = [tid for tid, d in indegree.items() if d == 0]
    order = []
    while ready:
        current = ready.pop()
        order.append(current)
        for dep in sim.children[current]:
            indegree[dep.child] -= 1
            if indegree[dep.child] == 0:
                ready.append(dep.child)
    return order


def task_features(sim, task, static_info) -> List[float]:
    incoming_payload = sum(dep.data_size for dep in sim.parents[task.task_id])
    return [
        _clip_finite(task.duration / _REF_DURATION),
        _clip_finite(task.cpu / 4.0),
        _clip_finite(task.memory / 4.0),
        _clip_finite(static_info["level"].get(task.task_id, 0) / 20.0),
        _clip_finite(len(sim.parents[task.task_id]) / 10.0),
        _clip_finite(len(sim.children[task.task_id]) / 10.0),
        _clip_finite(static_info["downstream"].get(task.task_id, 0.0) / (_REF_DURATION * 20)),
        _clip_finite(static_info["upward_rank"].get(task.task_id, 0.0) / (_REF_DURATION * 20)),
        _clip_finite(incoming_payload / _REF_PAYLOAD),
    ]


def node_features(sim, node_id) -> List[float]:
    state = sim.nodes[node_id]
    observation_age = sim.time - sim._last_observation_time
    return [
        _clip_finite(_safe_div(sim._observed_cpu[node_id], state.spec.cpu_capacity)),
        _clip_finite(_safe_div(sim._observed_memory[node_id], state.spec.memory_capacity)),
        _clip_finite(state.spec.cpu_capacity / 32.0),
        _clip_finite(state.spec.memory_capacity / 64.0),
        _clip_finite(state.spec.speed / 2.0),
        1.0 if state.spec.tier == "cloud" else 0.0,
        _clip_finite(observation_age / (sim.observation_delay + 1.0)),
    ]


def pair_features(sim, task, node_id) -> List[float]:
    state = sim.nodes[node_id]
    transfer_ready = max(
        (
            sim._finish_times[dep.parent] + sim._transfer_delay(
                sim.placements[dep.parent], node_id, dep.data_size
            )
            for dep in sim.parents[task.task_id]
        ),
        default=sim.time,
    )
    comm_cost = max(0.0, transfer_ready - sim.time)
    exec_duration = task.duration / state.spec.speed
    estimated_finish = max(sim.time, transfer_ready) + exec_duration
    return [
        _clip_finite(exec_duration / _REF_DURATION),
        _clip_finite(comm_cost / _REF_DURATION),
        _clip_finite((estimated_finish - sim.time) / _REF_DURATION),
        _clip_finite(_safe_div(task.cpu, sim._observed_cpu[node_id])),
        _clip_finite(_safe_div(task.memory, sim._observed_memory[node_id])),
        1.0 if (not task.allowed_tiers or state.spec.tier in task.allowed_tiers) else 0.0,
    ]


def global_features(sim) -> List[float]:
    completed = len(sim.completed)
    total = len(sim.tasks)
    ready_count = sum(
        1 for tid, task in sim.tasks.items()
        if tid not in sim.placements
        and all(dep.parent in sim.completed for dep in sim.parents[tid])
        and sim._task_ready_at[tid] <= sim.time
    )
    return [
        _clip_finite(sim.time / _REF_TIME),
        _clip_finite(completed / max(total, 1)),
        _clip_finite(ready_count / max(total, 1) * 10.0),
        _clip_finite(1.0 - completed / max(total, 1)),
    ]


def resolve_candidates(sim, candidate_pairs: List[Tuple[str, str]]):
    """Converts the (task_id, node_id) string pairs returned by
    ``EdgeCloudSchedulingEnv.get_candidate_actions`` into (Task, node_id)
    pairs expected by ``build_candidate_features``."""
    return [(sim.tasks[task_id], node_id) for task_id, node_id in candidate_pairs]


def build_candidate_features(sim, candidates: List[Tuple[object, str]]) -> dict:
    """``candidates``: list of (Task, node_id) pairs as produced by
    ``EdgeCloudSchedulingEnv.get_candidate_actions`` (resolved to Task
    objects by the caller). Returns a dict of flat float lists ready for
    tensor conversion, with consistent feature dimensionality regardless of
    the number of candidates (Task 4: supports variable-size action spaces
    without changing network parameter count)."""
    static_info = _dag_static_info(sim)
    rows = []
    for task, node_id in candidates:
        rows.append(
            task_features(sim, task, static_info)
            + node_features(sim, node_id)
            + pair_features(sim, task, node_id)
        )
    return {
        "candidate_features": rows,
        "global_features": global_features(sim),
        "feature_dim": len(TASK_FEATURE_NAMES) + len(NODE_FEATURE_NAMES) + len(PAIR_FEATURE_NAMES),
        "global_dim": len(GLOBAL_FEATURE_NAMES),
    }
