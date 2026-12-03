"""Deterministic sub-workflow extraction for imported WfCommons/Pegasus traces.

This module builds smaller, reproducible experimental workloads from a
workflow already produced by ``Envs.wfcommons_importer.import_montage_workflow``.
It reuses the existing ``Task`` and ``Dependency`` objects unchanged and does
not alter the simulator or any scheduling policy.

An extracted sub-workflow is a *derived Montage workload*: a connected induced
subgraph of one real Pegasus execution trace, not an independent Pegasus
execution instance. Multiple extractions from the same source workflow may
overlap and must not be treated as statistically independent samples.

Three extraction strategies are implemented for comparison:

* ``extract_topological_prefix`` (Strategy A) -- simple, reproducible, but on
  Montage it overrepresents the 651 root ``mProject`` tasks and produces very
  few internal dependencies for small target sizes.
* ``extract_connected_subgraph`` (Strategy B, **recommended primary
  strategy**) -- grows a connected region by randomized BFS over both
  predecessor and successor edges, hits the requested size exactly whenever
  the source graph has a large-enough connected component, preserves all
  original edges between selected tasks, and reports boundary dependencies
  explicitly.
* ``extract_dependency_closure`` (Strategy C) -- selects one or more target
  tasks together with their full transitive predecessor closure. On Montage
  this is impractical for small target sizes: the three ``mConcatFit``
  collector tasks alone have in-degree 1137, so any downstream target
  immediately pulls in a very large ancestor set. The actual closure size is
  reported rather than forced to match the request.
"""

from dataclasses import dataclass, field
import hashlib
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Envs.edge_cloud_simulator import Dependency, Task
from Envs.wfcommons_importer import ImportedWorkflow, ResourceProfile


class WorkflowExtractionError(ValueError):
    """Raised when an extraction request cannot be satisfied at all."""


@dataclass(frozen=True)
class BoundaryDependency:
    """A dependency edge of the original DAG with exactly one endpoint
    outside the extracted task set."""

    parent: str
    child: str
    data_size: float
    direction: str  # "external_input" (parent outside) or "external_output" (child outside)


@dataclass(frozen=True)
class ExtractionProvenance:
    """Everything required to document and reproduce one extracted workload."""

    source_dataset_name: str
    source_dataset_sha256: str
    extraction_strategy: str
    extraction_seed: Optional[int]
    target_task_count: Optional[int]
    actual_task_count: int
    selected_task_ids: Tuple[str, ...]
    preserved_edge_count: int
    boundary_dependencies: Tuple[BoundaryDependency, ...]
    external_input_assumption: str
    root_count: int
    leaf_count: int
    dag_depth: int
    total_reference_runtime_seconds: float
    weighted_critical_path_seconds: float
    total_dependency_payload_bytes: float
    resource_profile: ResourceProfile
    resource_assignment_seed: int
    connected_components: int
    size_limitation: Optional[str] = None


@dataclass(frozen=True)
class ExtractedWorkflow:
    tasks: List[Task]
    dependencies: List[Dependency]
    provenance: ExtractionProvenance


EXTERNAL_INPUT_ASSUMPTION = (
    "Boundary parent tasks are not included in the extracted workflow. Any "
    "file an included child task would have received from an excluded "
    "parent is assumed already available at simulation start (time 0); no "
    "producer task and no transfer delay are simulated for that input. "
    "Boundary dependencies are recorded for documentation and are not "
    "converted into Dependency objects."
)


def compute_source_hash(path) -> str:
    """SHA-256 of the untouched dataset file, for provenance only."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_adjacency(dependencies: Sequence[Dependency]):
    children: Dict[str, List[Dependency]] = defaultdict(list)
    parents: Dict[str, List[Dependency]] = defaultdict(list)
    for dep in dependencies:
        children[dep.parent].append(dep)
        parents[dep.child].append(dep)
    return children, parents


def _deterministic_topological_order(task_ids: Sequence[str], dependencies: Sequence[Dependency]) -> List[str]:
    children, parents = _build_adjacency(dependencies)
    indegree = {task_id: len(parents.get(task_id, [])) for task_id in task_ids}
    ready = sorted(task_id for task_id, degree in indegree.items() if degree == 0)
    ready = deque(ready)
    order = []
    while ready:
        current = ready.popleft()
        order.append(current)
        next_ready = []
        for dep in children.get(current, []):
            indegree[dep.child] -= 1
            if indegree[dep.child] == 0:
                next_ready.append(dep.child)
        if next_ready:
            ready.extend(sorted(next_ready))
            ready = deque(sorted(ready))
    if len(order) != len(task_ids):
        raise WorkflowExtractionError("source workflow dependencies are not acyclic")
    return order


def _validate_acyclic(task_ids: Sequence[str], edges: Sequence[Tuple[str, str]]):
    indegree = {task_id: 0 for task_id in task_ids}
    adjacency: Dict[str, List[str]] = {task_id: [] for task_id in task_ids}
    for parent, child in edges:
        adjacency[parent].append(child)
        indegree[child] += 1
    ready = [task_id for task_id, degree in indegree.items() if degree == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for child in adjacency[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited != len(task_ids):
        raise WorkflowExtractionError("extracted workflow dependencies must form a DAG")


def _connected_components(task_ids: Set[str], edges: Sequence[Tuple[str, str]]) -> int:
    undirected: Dict[str, Set[str]] = defaultdict(set)
    for parent, child in edges:
        undirected[parent].add(child)
        undirected[child].add(parent)
    seen: Set[str] = set()
    components = 0
    for task_id in task_ids:
        if task_id in seen:
            continue
        components += 1
        stack = [task_id]
        seen.add(task_id)
        while stack:
            current = stack.pop()
            for neighbor in undirected.get(current, ()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
    return components


def _structure_stats(task_by_id: Dict[str, Task], edges: Sequence[Tuple[str, str]]):
    task_ids = set(task_by_id)
    children: Dict[str, List[str]] = defaultdict(list)
    parents: Dict[str, List[str]] = defaultdict(list)
    for parent, child in edges:
        children[parent].append(child)
        parents[child].append(parent)
    roots = sorted(task_id for task_id in task_ids if not parents.get(task_id))
    leaves = sorted(task_id for task_id in task_ids if not children.get(task_id))
    topo = _deterministic_topological_order(sorted(task_ids), [
        Dependency(parent=p, child=c, data_size=0.0) for p, c in edges
    ])
    depth = {task_id: 0 for task_id in roots}
    critical = {task_id: task_by_id[task_id].duration for task_id in roots}
    for task_id in topo:
        for child in children.get(task_id, []):
            depth[child] = max(depth.get(child, 0), depth[task_id] + 1)
            candidate = critical.get(task_id, task_by_id[task_id].duration) + task_by_id[child].duration
            critical[child] = max(critical.get(child, 0.0), candidate)
    dag_depth = (max(depth.values()) + 1) if depth else (1 if task_ids else 0)
    critical_path = max(critical.values()) if critical else 0.0
    return roots, leaves, dag_depth, critical_path


def _finalize(
    imported: ImportedWorkflow,
    dataset_path,
    selected_ids: List[str],
    strategy_name: str,
    seed: Optional[int],
    target_size: Optional[int],
    size_limitation: Optional[str],
) -> ExtractedWorkflow:
    task_by_id = {task.task_id: task for task in imported.tasks}
    selected_set = set(selected_ids)
    internal_edges: List[Tuple[str, str]] = []
    boundary: List[BoundaryDependency] = []
    internal_dependencies: List[Dependency] = []
    for dep in imported.dependencies:
        parent_in = dep.parent in selected_set
        child_in = dep.child in selected_set
        if parent_in and child_in:
            internal_edges.append((dep.parent, dep.child))
            internal_dependencies.append(dep)
        elif parent_in and not child_in:
            boundary.append(BoundaryDependency(dep.parent, dep.child, dep.data_size, "external_output"))
        elif child_in and not parent_in:
            boundary.append(BoundaryDependency(dep.parent, dep.child, dep.data_size, "external_input"))

    _validate_acyclic(selected_ids, internal_edges)
    sub_task_by_id = {task_id: task_by_id[task_id] for task_id in selected_ids}
    roots, leaves, dag_depth, critical_path = _structure_stats(sub_task_by_id, internal_edges)
    components = _connected_components(selected_set, internal_edges)
    total_runtime = sum(task_by_id[task_id].duration for task_id in selected_ids)
    total_payload = sum(dep.data_size for dep in internal_dependencies)

    tasks = [task_by_id[task_id] for task_id in selected_ids]
    provenance = ExtractionProvenance(
        source_dataset_name=imported.provenance.workflow_name,
        source_dataset_sha256=compute_source_hash(dataset_path),
        extraction_strategy=strategy_name,
        extraction_seed=seed,
        target_task_count=target_size,
        actual_task_count=len(selected_ids),
        selected_task_ids=tuple(selected_ids),
        preserved_edge_count=len(internal_edges),
        boundary_dependencies=tuple(boundary),
        external_input_assumption=EXTERNAL_INPUT_ASSUMPTION,
        root_count=len(roots),
        leaf_count=len(leaves),
        dag_depth=dag_depth,
        total_reference_runtime_seconds=total_runtime,
        weighted_critical_path_seconds=critical_path,
        total_dependency_payload_bytes=total_payload,
        resource_profile=imported.provenance.resource_profile,
        resource_assignment_seed=imported.provenance.resource_assignment_seed,
        connected_components=components,
        size_limitation=size_limitation,
    )
    return ExtractedWorkflow(tasks=tasks, dependencies=internal_dependencies, provenance=provenance)


def extract_topological_prefix(
    imported: ImportedWorkflow, dataset_path, target_size: int
) -> ExtractedWorkflow:
    """Strategy A: first ``target_size`` tasks of a deterministic topological order."""
    if target_size < 1:
        raise WorkflowExtractionError("target_size must be at least 1")
    all_ids = sorted(task.task_id for task in imported.tasks)
    order = _deterministic_topological_order(all_ids, imported.dependencies)
    size_limitation = None
    if target_size > len(order):
        size_limitation = (
            f"requested {target_size} tasks but the source workflow only has "
            f"{len(order)} tasks after filtering"
        )
    selected = order[:min(target_size, len(order))]
    return _finalize(
        imported, dataset_path, selected, "topological_prefix", None, target_size, size_limitation
    )


def extract_connected_subgraph(
    imported: ImportedWorkflow, dataset_path, target_size: int, seed: int
) -> ExtractedWorkflow:
    """Strategy B (recommended): randomized BFS growth of a connected region.

    Starting from a seed-selected task, the region grows by repeatedly
    visiting predecessor and successor neighbors (randomized order, seeded)
    until exactly ``target_size`` tasks are selected or the reachable
    connected component is exhausted. All original edges between selected
    tasks are preserved; edges crossing the boundary are reported, not
    silently dropped.
    """
    if target_size < 1:
        raise WorkflowExtractionError("target_size must be at least 1")
    all_ids = sorted(task.task_id for task in imported.tasks)
    if not all_ids:
        raise WorkflowExtractionError("source workflow has no tasks to extract from")
    children, parents = _build_adjacency(imported.dependencies)
    rng = random.Random(seed)
    start = rng.choice(all_ids)

    selected: Set[str] = {start}
    queue: deque = deque([start])
    size_limitation = None
    while queue and len(selected) < target_size:
        current = queue.popleft()
        neighbor_ids = sorted(
            {dep.child for dep in children.get(current, [])}
            | {dep.parent for dep in parents.get(current, [])}
        )
        rng.shuffle(neighbor_ids)
        for neighbor in neighbor_ids:
            if neighbor not in selected and len(selected) < target_size:
                selected.add(neighbor)
                queue.append(neighbor)
    if len(selected) < target_size:
        size_limitation = (
            f"requested {target_size} tasks but the connected component reachable "
            f"from seed task {start!r} (seed={seed}) only contains {len(selected)} "
            f"tasks; the source DAG is not more densely connected around this start point"
        )

    selected_ids = sorted(selected, key=lambda task_id: all_ids.index(task_id))
    return _finalize(
        imported, dataset_path, selected_ids, "connected_subgraph", seed, target_size, size_limitation
    )


def extract_dependency_closure(
    imported: ImportedWorkflow, dataset_path, target_task_ids: Sequence[str]
) -> ExtractedWorkflow:
    """Strategy C: target task(s) plus their full transitive predecessor closure.

    The resulting size is whatever the closure actually is; on Montage this
    can be very large for any task downstream of a high fan-in collector
    (e.g. ``mConcatFit``, in-degree 1137), so no target size is accepted here
    -- only an explicit set of target tasks whose closure is then reported.
    """
    if not target_task_ids:
        raise WorkflowExtractionError("at least one target task id is required")
    task_ids = {task.task_id for task in imported.tasks}
    unknown = set(target_task_ids) - task_ids
    if unknown:
        raise WorkflowExtractionError(f"unknown target task id(s): {sorted(unknown)}")
    _, parents = _build_adjacency(imported.dependencies)
    selected: Set[str] = set()
    stack = list(target_task_ids)
    while stack:
        current = stack.pop()
        if current in selected:
            continue
        selected.add(current)
        for dep in parents.get(current, []):
            if dep.parent not in selected:
                stack.append(dep.parent)
    selected_ids = sorted(selected)
    size_limitation = (
        f"dependency closure of {sorted(target_task_ids)} contains {len(selected_ids)} "
        f"tasks; this strategy does not accept a target size because Montage fan-in "
        f"(up to in-degree 1137 at collector tasks) can make closures far larger than "
        f"any small requested size"
    )
    return _finalize(
        imported, dataset_path, selected_ids, "dependency_closure", None, None, size_limitation
    )


def workflows_are_distinct(a: ExtractedWorkflow, b: ExtractedWorkflow) -> bool:
    """True when two extracted workflows differ in selected tasks or edges."""
    tasks_a = {task.task_id for task in a.tasks}
    tasks_b = {task.task_id for task in b.tasks}
    edges_a = {(dep.parent, dep.child) for dep in a.dependencies}
    edges_b = {(dep.parent, dep.child) for dep in b.dependencies}
    return tasks_a != tasks_b or edges_a != edges_b
