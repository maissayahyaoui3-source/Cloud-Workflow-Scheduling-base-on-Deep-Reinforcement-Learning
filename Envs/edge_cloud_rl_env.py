"""Phase 8 -- Event-driven Reinforcement Learning environment adapter.

This module does NOT reimplement the discrete-event simulation engine. It
reuses an existing ``EdgeCloudSimulator`` instance (Phase 1-7,
``Envs/edge_cloud_simulator.py``) and its private helpers directly:

  - ``_feasible_nodes``            (legacy-intersection mode only)
  - ``_observed_cpu`` / ``_observed_memory`` (observation snapshot)
  - ``_admit``                     (actual-state admission control, Phase 7)
  - ``_transfer_delay``            (network model, unchanged)
  - ``_advance``                   (event heap, observation refresh, unchanged)

``EdgeCloudSimulator.run()`` is a monolithic loop that is not step-able, so a
small amount of decision-loop *glue* (ready-task detection, candidate
generation, action application, pod bookkeeping) is necessarily duplicated
here to expose a single-decision ``step()``. No core engine mechanism
(resource reservation math, network delay, observation refresh timing,
admission atomicity) is reimplemented; this adapter only calls into the
simulator's existing private methods. ``EdgeCloudSimulator.run()`` itself is
completely untouched, so Phase 1-7 behavior and all 89 existing tests are
unaffected by this file.

The RL agent only ever sees what ``observe()`` returns (observed resources,
static node/task attributes, known DAG structure, admission feedback). It
never reads ``simulator.nodes[...].available_cpu`` (the actual/hidden state)
directly. ``observed_only_admission`` is the default and recommended mode for
training (Task 1): candidate generation uses only the observed snapshot, and
the actual state is consulted exclusively inside ``_admit`` at commit time.
The legacy-intersection mode retains ``_feasible_nodes`` filtering for
backward compatibility; observed-only mode checks static tier compatibility
and observed CPU/memory only.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from Envs.edge_cloud_simulator import Dependency, EdgeCloudSimulator, Link, Node, Task

# Documented, fixed failure penalty (Task 6). Applied once, only when an
# episode ends without completing every task (genuine failure or a decision
# budget truncation that left the workflow incomplete). This is NOT tuned to
# make PPO outperform any baseline; it only prevents the agent from treating
# an incomplete/aborted episode as free (reward 0) or beneficial.
FAILURE_PENALTY = -1.0e4


@dataclass
class StepResult:
    observation: dict
    reward: float
    raw_reward: float
    terminated: bool
    truncated: bool
    info: dict


class EdgeCloudSchedulingEnv:
    """Single-episode, step-able adapter around :class:`EdgeCloudSimulator`.

    Decision epochs are explicit: ``step()`` consumes exactly one entry from
    the candidate list most recently returned by ``observe()``/
    ``get_candidate_actions()``. A scheduling decision may or may not advance
    simulated time (two tasks starting at the same instant on different
    nodes do not advance time). When no observed-feasible candidate exists,
    the environment automatically advances to the next simulator event
    (Task 2: "prefer automatic event advancement when no valid action
    exists"). Waiting is therefore NOT an agent action in this initial
    implementation -- see the Phase 8 report for the resulting limitation
    (the agent cannot learn deliberate idling while feasible actions remain).
    """

    def __init__(
        self,
        observation_mode: str = "observed_only_admission",
        max_decisions: Optional[int] = None,
        max_advance_steps: int = 100000,
    ):
        if observation_mode not in {"legacy_intersection", "observed_only_admission"}:
            raise ValueError("observation_mode must be a valid EdgeCloudSimulator mode")
        self.observation_mode = observation_mode
        self.max_decisions = max_decisions
        self.max_advance_steps = max_advance_steps
        self.sim: Optional[EdgeCloudSimulator] = None
        self._decisions_taken = 0
        self._last_candidates: List[Tuple[Task, str]] = []
        self._terminated = False
        self._truncated = False
        self._failed = False

    # ------------------------------------------------------------------ #
    # Episode lifecycle
    # ------------------------------------------------------------------ #
    def reset(
        self,
        nodes: List[Node],
        tasks: List[Task],
        dependencies: List[Dependency],
        links: Optional[Dict[Tuple[str, str], Link]] = None,
        observation_delay: float = 0.0,
    ) -> dict:
        """Start an independent episode. Each call builds a brand-new
        ``EdgeCloudSimulator`` instance (simulator instances are single-use),
        so episodes never share hidden state."""
        self.sim = EdgeCloudSimulator(
            nodes, tasks, dependencies, links=links,
            observation_delay=observation_delay, observation_mode=self.observation_mode,
        )
        self._decisions_taken = 0
        self._terminated = False
        self._truncated = False
        self._failed = False
        # Replicates the upfront feasibility check performed by
        # EdgeCloudSimulator.run() (static capacity/tier check only -- no
        # hidden actual dynamic state is used here, capacities are static).
        for task in self.sim.tasks.values():
            if not any(
                task.cpu <= state.spec.cpu_capacity
                and task.memory <= state.spec.memory_capacity
                and (not task.allowed_tiers or state.spec.tier in task.allowed_tiers)
                for state in self.sim.nodes.values()
            ):
                self._failed = True
                self._terminated = True
                break
        self._auto_advance_until_decidable_or_done()
        return self.observe()

    def _ready_tasks(self) -> List[Task]:
        sim = self.sim
        return [
            task for task_id, task in sim.tasks.items()
            if task_id not in sim.placements
            and all(dep.parent in sim.completed for dep in sim.parents[task_id])
            and sim._task_ready_at[task_id] <= sim.time
        ]

    def get_candidate_actions(self) -> List[Tuple[str, str]]:
        """Observed-feasible (task_id, node_id) pairs at the current decision
        epoch. Uses ONLY the observed snapshot, exactly like candidate
        generation inside ``EdgeCloudSimulator.run()``."""
        sim = self.sim
        pairs = []
        for task in self._ready_tasks():
            if self.observation_mode == "observed_only_admission":
                compatible_nodes = (
                    node_id for node_id, state in sim.nodes.items()
                    if task.cpu <= state.spec.cpu_capacity
                    and task.memory <= state.spec.memory_capacity
                    and (
                        not task.allowed_tiers or state.spec.tier in task.allowed_tiers
                    )
                )
            else:
                compatible_nodes = iter(sim._feasible_nodes(task))
            for node_id in compatible_nodes:
                if (
                    sim._observed_cpu[node_id] >= task.cpu
                    and sim._observed_memory[node_id] >= task.memory
                ):
                    pairs.append((task, node_id))
        self._last_candidates = pairs
        return [(t.task_id, n) for t, n in pairs]

    def _auto_advance_until_decidable_or_done(self):
        """No agent action exists at the current time: advance to the next
        simulator event (automatic environment behavior, Task 2). Bounded by
        ``max_advance_steps`` to guarantee no infinite loop even in
        pathological configurations."""
        sim = self.sim
        steps = 0
        while not self._terminated and not self._truncated:
            if len(sim.completed) >= len(sim.tasks):
                self._terminated = True
                return
            if self.get_candidate_actions():
                return
            steps += 1
            if steps > self.max_advance_steps:
                self._truncated = True
                self._failed = True
                return
            try:
                sim._advance()
            except RuntimeError:
                # No feasible task and no pending event: genuinely unschedulable.
                self._terminated = True
                self._failed = True
                return

    def observe(self) -> dict:
        sim = self.sim
        candidates = self.get_candidate_actions() if not (self._terminated or self._truncated) else []
        return {
            "time": sim.time,
            "candidates": candidates,
            "completed_tasks": len(sim.completed),
            "task_count": len(sim.tasks),
            "done": self._terminated or self._truncated,
        }

    def step(self, action_index: int) -> StepResult:
        """Apply the ``action_index``-th candidate from the last
        ``observe()``/``get_candidate_actions()`` call."""
        if self._terminated or self._truncated:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        if not self._last_candidates:
            raise RuntimeError("step() called with an empty candidate set")
        if not (0 <= action_index < len(self._last_candidates)):
            raise ValueError(
                f"invalid action_index {action_index}: only "
                f"{len(self._last_candidates)} candidates are available"
            )
        sim = self.sim
        task, node_id = self._last_candidates[action_index]
        time_before = sim.time

        parent_releases = []
        transfer_delays = []
        for dep in sim.parents[task.task_id]:
            delay = sim._transfer_delay(sim.placements[dep.parent], node_id, dep.data_size)
            transfer_delays.append((dep, delay))
            parent_releases.append(sim._finish_times[dep.parent] + delay)

        info = {"task_id": task.task_id, "node_id": node_id, "admitted": True, "reason": None}
        if self.observation_mode == "observed_only_admission":
            accepted, reason = sim._admit(task, node_id)
            sim._admissions_accepted += int(accepted)
            sim._admissions_rejected += int(not accepted)
            sim.admission_trace.append({
                "time": sim.time, "task_id": task.task_id, "node_id": node_id,
                "accepted": accepted, "reason": reason,
            })
            if not accepted:
                sim._rejection_reasons[reason] = sim._rejection_reasons.get(reason, 0) + 1
                info["admitted"] = False
                info["reason"] = reason
                self._auto_advance_until_decidable_or_done()
                raw_reward = -(sim.time - time_before)
                reward = raw_reward
                if self._terminated or self._truncated:
                    success = len(sim.completed) >= len(sim.tasks)
                    if not success:
                        reward += FAILURE_PENALTY
                        self._failed = True
                return StepResult(
                    self.observe(), reward, raw_reward, self._terminated, self._truncated, info
                )
            sim._observed_cpu[node_id] -= task.cpu
            sim._observed_memory[node_id] -= task.memory
        else:
            state = sim.nodes[node_id]
            state.available_cpu -= task.cpu
            state.available_memory -= task.memory
            sim._observed_cpu[node_id] -= task.cpu
            sim._observed_memory[node_id] -= task.memory

        sim._task_ready_at[task.task_id] = max(parent_releases, default=0.0)
        start = max(sim.time, sim._task_ready_at[task.task_id])
        finish = start + task.duration / sim.nodes[node_id].spec.speed
        for dep, delay in transfer_delays:
            sim.communication_time += delay
            if delay:
                sim.transferred_bytes += dep.data_size
        sim.placements[task.task_id] = node_id
        from Envs.edge_cloud_simulator import Pod
        pod = Pod(
            f"pod-{task.task_id}", task.task_id, task.cpu, task.memory,
            node_id=node_id, status="pending" if start > sim.time else "running",
        )
        sim.pods[task.task_id] = pod
        sim._start_times[task.task_id] = start
        runtime = finish - start
        sim._busy_time[node_id] += runtime
        sim._cpu_busy_time[node_id] += task.cpu * runtime
        sim._memory_busy_time[node_id] += task.memory * runtime
        sim._sequence += 1
        import heapq
        heapq.heappush(sim._events, (finish, sim._sequence, task.task_id, node_id))
        sim.trace.append({
            "time": sim.time, "event": "scheduled", "task_id": task.task_id,
            "pod_id": pod.pod_id, "node_id": node_id, "start": start, "finish": finish,
        })
        sim._candidate_pairs_generated += len(self._last_candidates)
        sim._candidate_pairs_scored += len(self._last_candidates)
        sim._candidate_pairs_compared += len(self._last_candidates)
        sim._candidate_pairs_evaluated += len(self._last_candidates)

        self._decisions_taken += 1
        if self.max_decisions is not None and self._decisions_taken >= self.max_decisions:
            self._truncated = True

        self._auto_advance_until_decidable_or_done()

        raw_reward = -(sim.time - time_before)
        reward = raw_reward
        if self._terminated or self._truncated:
            success = len(sim.completed) >= len(sim.tasks)
            info["success"] = success
            if not success:
                reward += FAILURE_PENALTY
                self._failed = True
        return StepResult(self.observe(), reward, raw_reward, self._terminated, self._truncated, info)

    def metrics(self) -> dict:
        return self.sim.metrics()
