# Phase 9, Task 8 — Mandatory Pre-Training Gate Report

Status: **GATE PASSED** (details below). Full 1000-episode x 3-seed campaign
is **NOT launched** — awaiting explicit approval per the Phase 9 instructions.

## 1. Regression tests (historical + new)

Command: `python -m unittest discover -s tests`

Result: **122/122 tests passed**, exit code 0
(89 historical Phase 1-7 tests + 12 `test_edge_cloud_rl_env.py` + 21
`test_ppo_agent.py`, the latter including the 2 new observation-leakage
tests and 3 new truncation/bootstrap tests added in this phase).

## 2. PPO numerical correctness (Task 1 audit)

Reviewed `rl/ppo_agent.py`, `rl/actor_critic.py`, `rl/rollout_buffer.py`:

- Probability ratio `exp(log_prob_new - log_prob_old)`: correct, computed
  from `ActorCritic.evaluate_actions` against the **stored** sampling-time
  candidate tensor (`Transition.candidate_features`), never a regenerated
  one — verified by `test_consistent_candidate_ordering_during_update`
  (perturbing the stored tensor changes the recomputed log-prob).
- Clipped surrogate `min(r*A, clip(r,1-eps,1+eps)*A)`: matches Schulman et
  al. (2017), implemented per-transition.
- Entropy and value losses: standard definitions, confirmed finite on real
  rollouts (`test_finite_losses_and_gradients`).
- GAE: standard backward recursion; **Task 2 fix applied this phase** (see
  below) — truncation no longer silently approximated as 0 bootstrap.
- Advantage normalization, gradient clipping, Adam step: present and
  exercised (`test_parameters_update_after_optimizer_step`).
- Checkpoint save/load: round-trips exactly (`test_checkpoint_save_and_load`).
- No explicit "action mask" tensor exists because infeasible pairs are
  never included in the candidate list in the first place (documented
  design in `rl/actor_critic.py`); this was re-verified, not merely
  asserted, via the observation-leakage tests below.

Correctness is evidenced by targeted unit tests, not solely by the
smoke-training run completing (per the explicit instruction not to equate
success with correctness).

## 3. Termination/truncation fix (Task 2)

**Code change**: `rl/rollout_buffer.py` (documentation clarified, no
functional change to the recursion itself — it already supported an
externally supplied `bootstrap_value`) and `train_edge_cloud_ppo.py`
(`run_episode` now returns a correctly computed `bootstrap_value`):

- True terminal states (success or terminal failure, `result.terminated`):
  bootstrap = 0.0 (exact).
- External truncation while the workflow is incomplete
  (`result.truncated and not result.terminated`): bootstrap = the Critic's
  own value estimate of the final post-truncation observation (via new
  `PPOAgent.value_of`), or exactly 0.0 if that final observation has zero
  remaining candidates.

New tests added: `TruncationBootstrapTests` (3 tests) in
`tests/test_ppo_agent.py` — confirm (a) terminal-success still gives
`sum(raw_rewards) == -makespan`, (b) a genuinely truncated episode produces
a non-hardcoded, finite bootstrap value from the Critic, (c) GAE never
crosses an episode-reset boundary (each episode uses its own fresh
`RolloutBuffer`).

**Failure penalty review**: `FAILURE_PENALTY = -1.0e4` versus the smoke-run
observed makespan range [28.9, 278.6] (mean 115.8): the penalty is
**36x to 346x** larger than any observed makespan, i.e. strongly dominant
without being numerically extreme (not 1e6+). In all 30 smoke episodes and
all unit tests, **no episode failed or was truncated incomplete under
normal (non-adversarial) conditions** — incomplete episodes do not occur
naturally at this scale, consistent with the Phase 7 finding that admission
rejection is rare/absent; the truncation test above only triggers the
penalty path via an artificially tight `max_decisions=2` limit, confirming
the mechanism works without claiming it fires in realistic training.

## 4. Observation leakage audit (Task 3)

Reviewed every use of `_feasible_nodes`, `_observed_cpu/_memory`, `_admit`,
`_advance`, `_transfer_delay` in `Envs/edge_cloud_rl_env.py` and
`rl/features.py`: candidate generation and all Actor/Critic feature inputs
use exclusively the observed snapshot and static node/task attributes;
`_admit` (hidden actual state) is consulted only at commit time inside
`step()`, never for ranking or features.

New tests (`ObservationLeakageTests`, 2 tests): (1) two simulator instances
sharing an identical observed snapshot but artificially diverged hidden
actual state produce **byte-identical candidate lists and feature
tensors**; (2) the hidden actual state can still correctly **reject** an
admission whose observed snapshot looked feasible (the pessimistic
`observed <= actual` invariant from Phase 7, re-confirmed here at the RL
layer). No artificial external workload dynamics were introduced into
production code — the divergent states are constructed only inside the
test.

## 5. Dataset / synthetic generator audit (Task 4)

Script: `audit_phase9_dataset.py` → `descriptionFiles/PHASE9_DATASET_AUDIT.json`.

Checks, all **PASS**: reproducibility (same seed -> identical DAG),
resource feasibility against the reference cluster, acyclicity, finite
features, no task-identity feature, no Pegasus-makespan feature.

**Important descriptive finding, documented not hidden**: with the
original fixed `max_layer_width=5`, the synthetic generator produced
markedly **deeper/narrower** DAGs (depth 8-12 at 30 tasks, max width 5)
than the real Montage dev workloads (depth 3, width up to 36 at the same
task counts) — Montage's image-mosaicking pipeline is characteristically
wide and shallow. **Code change**: `rl/workload_provider.training_curriculum`
now alternates a narrow/deep variant and a wide/shallow variant
(`max_layer_width` scaled with workflow size) to avoid training exclusively
on one unrepresentative topology. This is a diversification, not a claim
that either variant reproduces Montage's exact structure — no statistical
equivalence is claimed.

## 6. Train/validation/(test) separation (Task 5)

`configs/ppo_dataset_manifest.json` created: training uses 3 disjoint
synthetic seed streams (1234/2345/3456); validation uses a separate fixed
synthetic seed range (90000-90009) plus the existing Montage dev manifests
(explicitly labeled development, not held-out); no held-out Pegasus
instance is currently acquired — three concrete, schema-compatible
candidates (a second Montage instance, Epigenomics, CyberShake, all from
the same WfInstances repository) are identified and documented, with no
automatic download performed.

## 7. Files created/modified this phase

**Created**: `descriptionFiles/PHASE7_REPRODUCIBILITY_VERIFICATION.md`,
`descriptionFiles/PHASE9_DATASET_AUDIT.json`, `audit_phase9_dataset.py`,
`configs/ppo_dataset_manifest.json`, `configs/ppo_full_training.json`,
`descriptionFiles/PHASE9_PRETRAINING_GATE_REPORT.md` (this file).

**Modified**: `rl/rollout_buffer.py` (documentation precision, no logic
change), `rl/ppo_agent.py` (added `PPOAgent.value_of`), `train_edge_cloud_ppo.py`
(`run_episode` now returns and uses a correct truncation bootstrap),
`rl/workload_provider.py` (`training_curriculum` mixes narrow/wide DAG
topologies), `tests/test_ppo_agent.py` (+6 tests: 2 observation-leakage,
3 truncation-bootstrap already counted above, 1 formatting). No file from
Phases 1-7 was modified; `results/pegasus_*` directories untouched.

## 8. Measured computational performance

CPU-only (PyTorch 2.11.0+cpu, no GPU), 10 repetitions per size, full
episode including one PPO update per episode:

| Workflow size | Wall-clock / episode |
|---|---|
| 10 tasks | 64.6 ms |
| 30 tasks | 203.6 ms |
| 50 tasks | 338.2 ms |

## 9. Proposed full training matrix and estimated budget

3 seeds x 1000 episodes (curriculum: 200 @ ~10 tasks, 300 @ 20-30 tasks,
500 @ 10-50 mixed) = **3000 episodes total**.

Estimated wall-clock (using the measured per-size costs above, weighted by
the curriculum's actual size mix): **≈ 175 s/seed, ≈ 8.8 minutes for all
3 seeds**, CPU-only. This is a measured extrapolation, not a guess from
the smoke test's homogeneous 30-task workloads alone.

## 10. Remaining limitations

- No genuinely held-out Pegasus test instance yet (Task 5 plan proposed,
  not executed).
- Rollout storage/update remains per-transition (ragged), not batched —
  acceptable at this measured scale, a documented scalability limitation.
- Resource-configuration diversity (generous vs. constrained clusters) for
  curriculum stage 3 is recommended in `configs/ppo_full_training.json`
  but not yet implemented as additional JSON configs.
- Synthetic DAG topology diversification (narrow/wide mix) is a partial,
  documented mitigation, not a validated match to real scientific workflow
  structure.

## 11. Assessment: **PASS**

All 10 gate checklist items from Task 8 were executed with real commands
and real output (not simulated). The implementation is ready for the full
training campaign pending explicit user approval and a clean, committed
working tree (currently NOT committed — per the strict-scope instruction,
no commit is made automatically).
