# Observation-Model Proposal

## Current behavior and scientific consequence

Candidate generation currently combines two different information sources. `run()` calls `_feasible_nodes()`, which filters against the simulator's actual free CPU and memory, then filters those node/task pairs again against cached `_observed_cpu` and `_observed_memory`.

This intersection does not represent a scheduler acting only on a partial observation. If a stale snapshot overstates available capacity, the actual-state filter silently removes the infeasible action before the policy can select it. If the stale snapshot understates capacity, the candidate is hidden and the scheduler waits. The current delayed-observation experiment therefore models a conservative, one-sided loss of visible capacity, not symmetric uncertainty, attempted overcommit, or an admission failure. It can understate the impact of stale optimistic telemetry and removes the agent's ability to learn from admission outcomes.

The archived sensitivity results remain valid as results for this exact implementation. They should not be described as performance under a fully partially observable resource state or as a realistic Kubernetes scheduling admission loop.

## Proposed separation

Implement two distinct mechanisms without allowing observation-based proposal generation to inspect actual free resources:

1. **Observation-based candidate generation.** Generate ready task/node pairs using DAG readiness, static node attributes, declared tier constraints, and the latest observed CPU/memory snapshot. For a selected action, all dynamic resource eligibility checks use only the observation available to the policy. Candidate sets and policy ranking must not be silently intersected with actual capacity.
2. **Actual-state admission verification.** When a policy selects a candidate, atomically check the simulator's actual available CPU/memory. If the request fits, reserve resources and create the pod. If it does not, leave all resources and placements unchanged and produce an explicit admission-rejection result/event. Do not silently convert rejection into a different node choice.
3. **Explicit information boundary.** Decide whether and when the rejection event becomes observable to the policy. Returning it immediately models a scheduler that receives admission feedback; delaying or batching it models a different information channel. Record that choice as part of the environment definition and experiment metadata.
4. **No hidden-state leakage through helpers.** Keep actual admission checks out of the candidate list, heuristic pre-ranking, error-driven candidate pruning, and observation metrics. Actual state may be consulted only by the admission transition and simulator-internal event accounting.

## Scientific consequences and controls

With the separation, stale overestimates can produce rejected actions and wasted scheduling decisions, while stale underestimates can still hide feasible placements. These are distinct mechanisms and should be measured separately. Report rejection rate, rejected resource amount, delay from rejection to a successful placement, observation age, makespan, and utilization alongside candidate-set size. Clarify whether an admission rejection itself is an observation to the policy; otherwise two policies with different rejection feedback are not comparable.

For comparison with the historical baseline, preserve its behavior and artifacts. Add a separately named observation/admission mode or policy family; do not silently change the meaning of `stale_min_finish`. At zero observation delay, candidate generation and admission should agree for ordinary valid states, and existing deterministic outcomes should be preserved where the selected action is admitted. Add fixtures where the observed state is both more optimistic and more pessimistic than actual state, plus assertions that rejected admission leaves resources and placements unchanged.

## Implementation plan

1. Define an observation snapshot type and a candidate-generation helper whose inputs contain no live resource availability.
2. Define an admission result (accepted/rejected, reason, node, task, time) and an atomic admission method over actual capacity.
3. Specify how a rejection updates the event loop and what the policy observes; add explicit rejection metrics and trace records.
4. Add deterministic tests for stale overestimate, stale underestimate, repeated rejection, simultaneous release, and zero-delay equivalence.
5. Add a separate experiment mode with full provenance metadata and paired workloads; keep outputs under new filenames.
6. Re-run the same 16-cell grid into new outputs, compare against the historical baseline using paired per-workflow differences, and document the changed action semantics before training or evaluating an RL policy.

This is a proposal only. The observation-based candidate/admission architecture is not implemented by the simulator audit.
