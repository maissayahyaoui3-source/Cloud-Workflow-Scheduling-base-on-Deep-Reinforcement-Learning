"""Phase 8, Task 8 -- Training/validation workload provider.

Two sources, explicitly kept separate (no automatic shuffling of sources):

1. ``synthetic_layered_dag``: a minimal, reproducible synthetic DAG generator
   (NOT a reuse of the legacy ``Envs/clusterEnv.py`` loader, which expects
   pre-generated ``.npy`` files in a different unit system and task/edge
   representation incompatible with ``Envs.edge_cloud_simulator.Task`` --
   verified by inspection, Task 0). Produces layered random DAGs with
   controllable size, parallelism (layer width), task duration, CPU/memory
   demand and communication payload ranges, seeded for reproducibility. Used
   for PPO training and internal validation (Task 8 curriculum: ~10, 20-30,
   up to 50 tasks).

2. ``montage_dev_workload``: reuses the EXISTING Montage sub-workflow
   manifests (``datasets/pegasus/workloads/<size>/seed<k>.json``, produced by
   ``Envs.workflow_extractor`` in Phase 3) via
   ``run_montage_pilot_experiments.reconstruct_workload``. These 25
   instances have already been extensively used to develop and tune every
   heuristic baseline (Phase 4-7): they are treated here as a DEVELOPMENT
   benchmark, not an unseen test set, exactly as instructed. No additional
   original Pegasus execution instance is available in this repository for
   a genuinely held-out final test (Task 8); this limitation is reported
   explicitly, not silently worked around, and Phase 9 should acquire a
   second Pegasus/WfCommons instance before any held-out claim is made.

Normalization statistics used in ``rl/features.py`` are fixed, structural
constants (node capacities, a documented duration/payload reference scale),
never fit on any workload from either source, so there is no leakage.
"""

import random
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

from Envs.edge_cloud_simulator import Dependency, Node, Task

DATASET_PATH = Path("datasets/pegasus/montage.json")


def reference_nodes() -> List[Node]:
    """The same reference cluster used throughout Phase 4-7
    (configs/edge_cloud_pegasus_c_constrained.json), loaded directly to
    avoid any duplicated literal node definition."""
    from edge_cloud_experiment import load_config
    nodes, _, _, links = load_config(Path("configs/edge_cloud_pegasus_c_constrained.json"))
    return nodes, links


def synthetic_layered_dag(
    n_tasks: int, seed: int,
    duration_range: Tuple[float, float] = (1.0, 20.0),
    cpu_range: Tuple[float, float] = (0.5, 3.0),
    memory_range: Tuple[float, float] = (0.5, 3.0),
    payload_range: Tuple[float, float] = (0.0, 2.0e6),
    max_layer_width: int = 5,
):
    """Reproducible layered random DAG: tasks are assigned to layers of
    random width (<= max_layer_width); every task in layer k>0 gets 1-2
    parents sampled from layer k-1 (guarantees a DAG, no cycles possible by
    construction). Returns (tasks, dependencies)."""
    rng = random.Random(seed)
    layers: List[List[str]] = []
    remaining = n_tasks
    task_ids = []
    layer_of = {}
    idx = 0
    while remaining > 0:
        width = min(remaining, rng.randint(1, max_layer_width))
        layer = []
        for _ in range(width):
            tid = f"t{idx}"
            layer.append(tid)
            layer_of[tid] = len(layers)
            task_ids.append(tid)
            idx += 1
        layers.append(layer)
        remaining -= width

    tasks = [
        Task(
            tid,
            duration=round(rng.uniform(*duration_range), 3),
            cpu=round(rng.uniform(*cpu_range), 3),
            memory=round(rng.uniform(*memory_range), 3),
        )
        for tid in task_ids
    ]
    dependencies = []
    for layer_index in range(1, len(layers)):
        for tid in layers[layer_index]:
            n_parents = rng.randint(1, min(2, len(layers[layer_index - 1])))
            parents = rng.sample(layers[layer_index - 1], n_parents)
            for parent in parents:
                dependencies.append(
                    Dependency(parent, tid, data_size=round(rng.uniform(*payload_range), 1))
                )
    return tasks, dependencies


def training_curriculum(seed: int = 0):
    """Task 8 curriculum: small (~10), medium (20-30), larger (up to 50).

    Phase 9, Task 4 finding: with the default ``max_layer_width=5``, this
    generator produces markedly DEEPER and NARROWER DAGs (observed depth
    8-12 for 30-task instances) than the real Montage development workloads
    (observed depth 3, width up to 36 for the same task counts) -- Montage's
    fan-out structure is wide/shallow, typical of image-mosaicking pipelines.
    To avoid silently training exclusively on an unrepresentative topology,
    the curriculum mixes a WIDE/SHALLOW variant (``max_layer_width`` scaled
    with workflow size, approximating Montage's wide fan-out) alongside the
    original narrow/deep variant, both still synthetic and clearly
    documented as such -- this is a diversification, not a claim that either
    variant reproduces real Montage structure exactly (Task 4 instruction:
    do not assume resemblance without evidence)."""
    sizes = [10, 10, 20, 30, 30, 40, 50]
    rng = random.Random(seed)
    episodes = []
    for i, size in enumerate(sizes):
        episode_seed = rng.randint(0, 1_000_000)
        wide = (i % 2 == 1)
        width = max(5, size // 2) if wide else 5
        tasks, deps = synthetic_layered_dag(size, episode_seed, max_layer_width=width)
        label = "wide" if wide else "narrow"
        episodes.append((f"synthetic-{label}-{size}-{episode_seed}", tasks, deps))
    return episodes


def montage_dev_workload(size: int, seed: int):
    """Reuses the existing Phase 3 manifest + extractor exactly as Phase 4-7
    do, via run_montage_pilot_experiments.reconstruct_workload. Marked
    'dev' because these 25 instances were already used to tune every
    existing heuristic (Task 8 instruction)."""
    from Envs.wfcommons_importer import import_montage_workflow
    from Envs.workflow_extractor import compute_source_hash
    from run_montage_pilot_experiments import reconstruct_workload

    imported = import_montage_workflow(DATASET_PATH)
    dataset_hash = compute_source_hash(DATASET_PATH)
    extracted = reconstruct_workload(size, seed, imported, dataset_hash)
    return list(extracted.tasks), list(extracted.dependencies)
