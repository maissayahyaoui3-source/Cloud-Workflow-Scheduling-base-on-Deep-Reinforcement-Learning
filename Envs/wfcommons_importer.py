"""Importer for WfCommons/Pegasus workflow traces (schema version 1.6).

This module converts a locally stored WfCommons JSON instance (for example the
Montage workflow exported from https://github.com/wfcommons/WfInstances) into
``Task`` and ``Dependency`` objects compatible with the existing
``Envs.edge_cloud_simulator`` discrete-event simulator. It does not execute
Pegasus or HTCondor, does not modify the simulator or its scheduling policies,
and never mutates the source dataset file.

Measured versus synthetic attributes
-------------------------------------
* ``Task.duration`` is the *measured* ``runtimeInSeconds`` recorded by the
  original Pegasus/WRENCH execution trace. It is not rescaled.
* ``Dependency.data_size`` is *derived* from measured file sizes: for an edge
  (parent -> child) it is the sum of ``sizeInBytes`` for files that are both an
  output of the parent and an input of the child.
* ``Task.cpu`` and ``Task.memory`` are **synthetic**. The dataset does not
  provide a validated per-task CPU or memory request (``avgCPU`` is a recorded
  utilization sample on heterogeneous historical hardware, not a Kubernetes
  resource request, and the per-machine memory capacity is not a per-task
  requirement). A configurable, seeded, reproducible assignment is used
  instead, and is clearly reported as synthetic in the import provenance.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from Envs.edge_cloud_simulator import Dependency, Task

SUPPORTED_SCHEMA_VERSIONS = {"1.6"}


class WfCommonsImportError(ValueError):
    """Raised when the dataset fails structural or semantic validation."""


@dataclass(frozen=True)
class ResourceProfile:
    """Configurable synthetic CPU/memory assignment range.

    Values are expressed in the same abstract units used by
    ``Envs.edge_cloud_simulator.Node`` capacities (see the committed configs
    under ``configs/``, which use small integer-like capacities such as 4-100).
    The default range is deliberately modest relative to those capacities so
    that imported workflows remain schedulable without implying any specific
    real hardware sizing.
    """

    name: str = "default-synthetic-v1"
    cpu_min: float = 0.5
    cpu_max: float = 4.0
    memory_min: float = 0.5
    memory_max: float = 4.0

    def __post_init__(self):
        for value, label in (
            (self.cpu_min, "cpu_min"), (self.cpu_max, "cpu_max"),
            (self.memory_min, "memory_min"), (self.memory_max, "memory_max"),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive")
        if self.cpu_min > self.cpu_max:
            raise ValueError("cpu_min must not exceed cpu_max")
        if self.memory_min > self.memory_max:
            raise ValueError("memory_min must not exceed memory_max")


@dataclass(frozen=True)
class ExclusionRecord:
    task_id: str
    reason: str


@dataclass(frozen=True)
class Provenance:
    """Metadata describing where an imported workflow came from and how
    synthetic attributes were produced, kept separate from measured data."""

    source_path: str
    workflow_name: str
    schema_version: str
    created_at: str
    author: Optional[str]
    runtime_system: Optional[dict]
    recorded_makespan_seconds: Optional[float]
    original_task_count: int
    excluded_task_count: int
    imported_task_count: int
    dependency_count: int
    resource_profile: ResourceProfile
    resource_assignment_seed: int
    excluded_tasks: Tuple[ExclusionRecord, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ImportedWorkflow:
    tasks: List[Task]
    dependencies: List[Dependency]
    provenance: Provenance


def _derive_rng(seed: int, salt: str) -> random.Random:
    """Deterministic per-key RNG: identical (seed, salt) always reproduces the
    same stream, independent of dict/iteration order or Python's hash seed."""
    digest = hashlib.sha256(f"{seed}|{salt}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def assign_synthetic_resources(
    task_ids, profile: ResourceProfile = ResourceProfile(), seed: int = 0
) -> Dict[str, Tuple[float, float]]:
    """Deterministically assign (cpu, memory) demands per task id.

    The same task id, profile and seed always yield the same values,
    regardless of call order, so every scheduling policy compared in an
    experiment sees identical resource requests for the same task.
    """
    assignment = {}
    for task_id in task_ids:
        cpu_rng = _derive_rng(seed, f"cpu:{task_id}:{profile.name}")
        memory_rng = _derive_rng(seed, f"memory:{task_id}:{profile.name}")
        cpu = cpu_rng.uniform(profile.cpu_min, profile.cpu_max)
        memory = memory_rng.uniform(profile.memory_min, profile.memory_max)
        assignment[task_id] = (cpu, memory)
    return assignment


def _load_raw(path) -> dict:
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def _validate_runtime(task_id, runtime):
    if isinstance(runtime, bool) or not isinstance(runtime, (int, float)):
        raise WfCommonsImportError(f"task {task_id} has a non-numeric runtimeInSeconds")
    if not math.isfinite(runtime) or runtime < 0:
        raise WfCommonsImportError(f"task {task_id} has an invalid runtimeInSeconds: {runtime}")


def _validate_acyclic(task_ids, edges):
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
        raise WfCommonsImportError("imported workflow dependencies must form a DAG")


def _is_isolated_zero_runtime(task_id, spec_task, exec_task):
    return (
        not spec_task.get("parents")
        and not spec_task.get("children")
        and exec_task.get("runtimeInSeconds") == 0
        and "avgCPU" not in exec_task
        and "machines" not in exec_task
    )


def import_montage_workflow(
    path,
    resource_profile: ResourceProfile = ResourceProfile(),
    resource_seed: int = 0,
    exclude_isolated_zero_runtime_tasks: bool = True,
    allowed_tiers: Tuple[str, ...] = (),
) -> ImportedWorkflow:
    """Import a local WfCommons JSON instance (schema version 1.6).

    Parameters
    ----------
    path:
        Path to the untouched WfCommons/Pegasus JSON file, e.g.
        ``datasets/pegasus/montage.json``.
    resource_profile:
        Synthetic CPU/memory assignment range (see ``ResourceProfile``).
    resource_seed:
        Seed controlling the deterministic synthetic resource assignment.
    exclude_isolated_zero_runtime_tasks:
        When True (default), tasks with no parents, no children, a recorded
        runtime of exactly zero, and no execution metadata (``avgCPU`` /
        ``machines``) are excluded and reported in the provenance. Set to
        False to import the complete original workflow unfiltered.
    allowed_tiers:
        Optional tier restriction applied identically to every imported task
        (passed through to ``Task.allowed_tiers``).
    """
    raw = _load_raw(path)
    schema_version = str(raw.get("schemaVersion"))
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise WfCommonsImportError(
            f"unsupported WfCommons schema version: {schema_version!r} "
            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})"
        )
    workflow = raw.get("workflow", {})
    specification = workflow.get("specification", {})
    execution = workflow.get("execution", {})
    spec_tasks = specification.get("tasks", [])
    exec_tasks = execution.get("tasks", [])
    files = specification.get("files", [])

    spec_ids = [t["id"] for t in spec_tasks]
    if len(spec_ids) != len(set(spec_ids)):
        raise WfCommonsImportError("specification task IDs are not unique")
    exec_ids = [t["id"] for t in exec_tasks]
    if len(exec_ids) != len(set(exec_ids)):
        raise WfCommonsImportError("execution task IDs are not unique")

    spec_by_id = {t["id"]: t for t in spec_tasks}
    exec_by_id = {t["id"]: t for t in exec_tasks}

    missing_exec = set(spec_by_id) - set(exec_by_id)
    if missing_exec:
        raise WfCommonsImportError(
            f"{len(missing_exec)} specification task(s) have no matching "
            f"execution record, e.g. {sorted(missing_exec)[:5]}"
        )
    missing_spec = set(exec_by_id) - set(spec_by_id)
    if missing_spec:
        raise WfCommonsImportError(
            f"{len(missing_spec)} execution task(s) have no matching "
            f"specification record, e.g. {sorted(missing_spec)[:5]}"
        )

    file_ids = {f["id"] for f in files}
    for task in spec_tasks:
        task_id = task["id"]
        for child in task.get("children", []):
            if child not in spec_by_id:
                raise WfCommonsImportError(
                    f"task {task_id} references unknown child {child!r}"
                )
            if task_id not in spec_by_id[child].get("parents", []):
                raise WfCommonsImportError(
                    f"inconsistent edge: {task_id} lists child {child!r} but "
                    f"{child!r} does not list {task_id!r} as a parent"
                )
        for parent in task.get("parents", []):
            if parent not in spec_by_id:
                raise WfCommonsImportError(
                    f"task {task_id} references unknown parent {parent!r}"
                )
            if task_id not in spec_by_id[parent].get("children", []):
                raise WfCommonsImportError(
                    f"inconsistent edge: {task_id} lists parent {parent!r} but "
                    f"{parent!r} does not list {task_id!r} as a child"
                )
        for file_list in ("inputFiles", "outputFiles"):
            for file_id in task.get(file_list, []):
                if file_id not in file_ids:
                    raise WfCommonsImportError(
                        f"task {task_id} references unknown file {file_id!r} in {file_list}"
                    )

    for task_id, exec_task in exec_by_id.items():
        _validate_runtime(task_id, exec_task.get("runtimeInSeconds"))

    excluded: List[ExclusionRecord] = []
    included_ids = []
    for task_id in spec_by_id:
        spec_task = spec_by_id[task_id]
        exec_task = exec_by_id[task_id]
        if exclude_isolated_zero_runtime_tasks and _is_isolated_zero_runtime(
            task_id, spec_task, exec_task
        ):
            excluded.append(ExclusionRecord(
                task_id=task_id,
                reason=(
                    "isolated task (no parents, no children) with "
                    "runtimeInSeconds == 0 and no avgCPU/machines execution metadata"
                ),
            ))
        else:
            included_ids.append(task_id)
    included_set = set(included_ids)

    resource_assignment = assign_synthetic_resources(
        included_ids, resource_profile, resource_seed
    )

    tasks: List[Task] = []
    for task_id in included_ids:
        duration = float(exec_by_id[task_id]["runtimeInSeconds"])
        cpu, memory = resource_assignment[task_id]
        tasks.append(Task(
            task_id=task_id,
            duration=duration,
            cpu=cpu,
            memory=memory,
            allowed_tiers=tuple(allowed_tiers),
        ))

    file_sizes = {f["id"]: f["sizeInBytes"] for f in files}
    edges: List[Tuple[str, str]] = []
    dependencies: List[Dependency] = []
    for task_id in included_ids:
        spec_task = spec_by_id[task_id]
        output_files = set(spec_task.get("outputFiles", []))
        for child_id in spec_task.get("children", []):
            if child_id not in included_set:
                continue
            child_inputs = set(spec_by_id[child_id].get("inputFiles", []))
            shared = output_files & child_inputs
            payload = sum(file_sizes[f] for f in shared)
            edges.append((task_id, child_id))
            dependencies.append(Dependency(
                parent=task_id, child=child_id, data_size=float(payload)
            ))

    _validate_acyclic(included_ids, edges)

    provenance = Provenance(
        source_path=str(path),
        workflow_name=raw.get("name", ""),
        schema_version=schema_version,
        created_at=raw.get("createdAt", ""),
        author=(raw.get("author") or {}).get("name") if isinstance(raw.get("author"), dict) else raw.get("author"),
        runtime_system=raw.get("runtimeSystem"),
        recorded_makespan_seconds=execution.get("makespanInSeconds"),
        original_task_count=len(spec_tasks),
        excluded_task_count=len(excluded),
        imported_task_count=len(tasks),
        dependency_count=len(dependencies),
        resource_profile=resource_profile,
        resource_assignment_seed=resource_seed,
        excluded_tasks=tuple(excluded),
    )

    return ImportedWorkflow(tasks=tasks, dependencies=dependencies, provenance=provenance)
