# Edge–Cloud Simulator Audit

## Scope

The audit covers `../Envs/edge_cloud_simulator.py`, focusing on event advancement, feasibility, cached observations, transfer delay, task-scoped pod state, and metrics. The five reported behaviors were reproduced against the pre-audit implementation using bounded probes. Corrections are limited to these behaviors; policy ordering and the observation-candidate architecture are unchanged.

## Findings and corrections

| Finding | Evidence before correction | Correction |
|---|---|---|
| Permanently infeasible tasks can keep the event loop alive forever when `observation_delay > 0`. | A bounded probe of an edge-only cluster and a cloud-only task advanced to times 1, 2, and 3, recording three `observation_refreshed` events without progress. `_advance()` kept scheduling the next observation deadline although no task could ever fit. | `run()` now checks each task against static node capacity and tier constraints before scheduling. An impossible workload raises an explicit `RuntimeError` instead of manufacturing future observation events. |
| Equal-time completions were handled one heap entry at a time, so scheduling could run between simultaneous releases. | With two one-unit tasks on separate nodes, a one-unit observation delay, and a third task requiring the second node, `stale_min_finish` started the waiter at time 2 although both resources were released at time 1. The first completion refreshed only a partial resource snapshot; the second completion at the same time could not refresh it again. | `_advance()` now processes all completions at the next timestamp before returning control to the scheduler. Resource observation is refreshed after the batch, so decisions see one consistent same-time state. |
| A pod could be reported as `running` before its computation start when parent data had a non-zero transfer delay. | A child scheduled at time 2 with a computed start time of 7 was observed as `running` at time 2. | Such pods are now `pending` until their recorded start time; they transition to `running` at that event. A zero-wait placement remains `running` immediately. |
| The `transfer_ready` branch was unreachable for a delayed task. | `_task_ready_at` only becomes a future timestamp when the task is placed, while the old event search required that same task not to be in `placements`. The predicate therefore excluded every future transfer release. A cross-tier parent/child probe emitted no `transfer_ready` event. | Future start events are now derived from placed pods whose status is `pending`. At the start timestamp the pod transitions to `running` and a `transfer_ready` trace event is emitted. |
| A missing network link could fail after the target node's resources had already been reserved. | With a completed edge parent, a cloud-only child, and no link, `run()` raised the expected missing-link `ValueError` but left the cloud node at 1 CPU/1 memory available instead of its initial 2/2. | The selected task's parent transfer delays and release times are computed before resource reservation, placement, pod creation, or communication counters are changed. |

The missing-link regression also verifies that the child has no placement or pod after failure. The delayed-pod regression inspects state between scheduling and start, not only the final completed status.

## Observation-model boundary

`_feasible_nodes()` still filters by actual free resources, and `run()` then intersects those results with cached observed CPU and memory. That implementation choice was intentionally not changed in this audit: replacing it changes the action support and admission semantics of the scheduler. Its scientific consequences and a separate implementation proposal are documented in [OBSERVATION_MODEL_PROPOSAL.md](../OBSERVATION_MODEL_PROPOSAL.md).

## Validation

Before changes, `python -m unittest discover -s tests -v` ran 17 tests in 1.705 seconds and passed. After adding four focused regression tests and applying the corrections, the same command ran 21 tests in 1.324 seconds and passed. The pre-correction cases and their observed values are recorded above; the post-correction assertions are in `../tests/test_edge_cloud_simulator.py`.

The audit does not claim that the simulator models bandwidth contention, transfer overlap, Kubernetes admission, or live cluster behavior. Communication delays remain deterministic release delays, and the simulator remains single-use per instance.
