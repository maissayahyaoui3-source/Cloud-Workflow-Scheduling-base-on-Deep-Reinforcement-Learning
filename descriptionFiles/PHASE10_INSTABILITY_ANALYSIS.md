# Phase 10: PPO stability diagnosis and controlled experiment design

Status: **diagnostic and design only; no new training campaign or held-out
benchmark was launched**. The historical Phase 9 report and results are
preserved. The present report qualifies claims in that report where the
recorded evidence is insufficient.

## 1. Phase 9 provenance and reproducibility audit

Phase 9 metadata records commit `972e97781a44e3b01d70cb46ff65eb0f10552cb1`
and `git_dirty: true`. These values were collected **after each seed finished**,
not before the campaign. They do not prove the exact commit or clean state at
the start of the run. The current commit when the Phase 10 audit ran was
`9e85c3343531fe81cb1d378a68c11872b86f2823`. All 24 recorded per-seed source
hashes match the current bytes, including the runner; see
`results/phase10_diagnostics/phase9_source_hashes.csv`. Phase 9 did not
record execution-time hashes of its configuration, dataset manifest, cluster
config or original Montage dataset, so current hashes in `provenance.json`
cannot retrospectively establish their exact historical contents. A dirty
working tree is not made reproducible merely by recording a subset of source
hashes. No claim of complete reproduction is justified.

Reconstructing the current runner's three curricula matches all 3,000 logged
workload names, sizes and delays. Their canonical workload fingerprints are
3,000 distinct values. The recorded curriculum alternates topology labels
and cycles observation delays; wide and narrow use identical width 5 for
10-task workflows. The only cluster used was the reference constrained
cluster. The Phase 9 validation protocol was 50 synthetic DAGs, all with
default width 5, plus five overlapping Montage-development subgraphs, all at
delay 0. PPO was evaluated deterministically every 25 completed episodes.
The best checkpoint was chosen by lowest completed-case mean makespan provided
completion was at least 50%; this was **not** completion-first selection.

Six saved checkpoints were re-evaluated on all 55 original validation cases:
**330/330** recorded makespans and completion results reproduced within
`1e-9` tolerance; see `phase9_checkpoint_reproduction.csv`. This verifies
those checkpoint evaluations in the present environment, not the entire
training trajectory. Only `best.pt` and `last.pt` survive: periodic saves
overwrote `last.pt`. Checkpoints contain model and optimizer states and feature
dimensions, but not the full configuration, training progress, RNG states,
or validation history. Phase 9 logs contain no per-episode wall time, explicit
termination/truncation flags, KL, clip fraction, explained variance, or
probability ratios. The 3,000 records all have completed task counts, but
**a separate historical truncation count cannot be reconstructed**. The
previous report's statement “zero failed or truncated” and its blanket
reproducibility claim therefore overstate the evidence. Training logs are
written at the end of each seed, not persistently after every episode.

## 2. Recorded instability

All episode-level reward, makespan, actor loss, critic loss, entropy, and
pre-clipping gradient-norm values are finite in the recorded logs. The values
of loss, entropy and gradient norm are averages of per-transition quantities
in the **last PPO update epoch**, not measurements over the entire update.
The gradient norm is measured before clipping at 0.5. Across all episodes,
mean gradient norms are 410.37, 425.82, and 382.62 respectively; maximum
logged episode-averaged values are 14,530.38, 8,250.56, and 5,718.60. These
are not individual-step maxima. Large pre-clip values demonstrate frequent
large gradients, not necessarily excessive post-clip steps or numerical
divergence.

| Seed | Stage | Mean reward | Mean actor loss | Mean critic loss | Mean entropy | Mean pre-clip norm | Completed |
|---|---|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | -48.18 | -0.00055 | 77.38 | 1.305 | 291.15 | 200/200 |
| 1234 | 2 | -84.82 | -0.00068 | 32.63 | 1.266 | 315.49 | 300/300 |
| 1234 | 3 | -99.34 | 0.00025 | 83.91 | 1.300 | 514.99 | 500/500 |
| 2345 | 1 | -46.66 | -0.00146 | 72.64 | 1.288 | 254.66 | 200/200 |
| 2345 | 2 | -85.66 | -0.00072 | 38.03 | 1.282 | 353.93 | 300/300 |
| 2345 | 3 | -100.66 | -0.00161 | 74.37 | 1.297 | 537.42 | 500/500 |
| 3456 | 1 | -46.72 | -0.00078 | 74.73 | 1.313 | 288.37 | 200/200 |
| 3456 | 2 | -86.58 | -0.00034 | 35.21 | 1.276 | 345.81 | 300/300 |
| 3456 | 3 | -96.77 | 0.00168 | 55.44 | 1.286 | 442.41 | 500/500 |

These are averages on different training distributions: raw reward and
makespan changes across stages alone do not measure learning. Task sizes
and topology-specific training summaries are in `phase9_by_size_topology.csv`.
Entropy is not normalized by the number of feasible actions, which varies
with workload; stage-mean entropy cannot establish whether exploration
collapsed. Critic MSE and reward magnitude alone do not establish that reward
scaling caused the deterioration.

Original fixed-validation best versus final:

| Seed | Best episode count | Best mean (s) | Last mean (s) | Best baseline mean (s) |
|---|---:|---:|---:|---:|
| 1234 | 100 | 61.005 | 147.039 | 63.839 |
| 2345 | 350 | 62.474 | 143.029 | 63.839 |
| 3456 | 75 | 61.951 | 82.420 | 63.839 |

Episode counts above are one-based; metadata's best indices are 99, 349 and
74. All historical validation checkpoints reported 55/55 completed cases.
These best scores are selected after repeated evaluation on the same
development set and are optimistic selection estimates, not evidence of
held-out superiority.

Immediately around stage boundaries (175/200/225 and 475/500/525 completed
episodes respectively), means were:

| Seed | Around 200 | Around 500 |
|---|---|---|
| 1234 | 70.04 / 70.03 / 72.68 | 70.21 / 70.06 / 69.86 |
| 2345 | 70.48 / 71.90 / 72.46 | 70.16 / 147.39 / 143.75 |
| 3456 | 143.07 / 118.42 / 74.13 | 70.25 / 70.84 / 68.97 |

Critically, checkpoint 500 is evaluated **after the last stage 2 episode,
before stage 3 begins**. Thus the severe 2345 deterioration at 500 cannot be
attributed to the stage 3 transition; 3456 improves after 200. Validation
oscillations are real but do not establish a common transition-caused effect.
The checkpoint 25-episode spacing does not resolve exactly when changes
occurred. Full per-workload validation and boundary CSVs preserve the
underlying paired observations.

## 3. Expanded fixed development validation

`configs/phase10_validation.json` documents 35 labeled workloads:
five sizes, three fixed generator seeds and two synthetic width settings,
plus five Montage-dev subgraphs. Each is evaluated at delays 0, 5 and 20 s,
for 105 cases per policy, on identical reference nodes and links. At size
10 both width settings equal 5; three DAGs are therefore duplicated under
two labels: 35 labels but **32 distinct fingerprints**, and 105 cases but
96 distinct DAG-delay combinations. The grid consequently gives those
10-task DAGs extra weight. Other sizes have paired generator seeds, but
width changes the generator's random draws, so they are not the same DAG
with only a topology change. Montage subgraphs share one source execution.
These cases are not independent real executions.

The 3,000 reconstructed training fingerprints have no exact collision with
the development workloads. Separate RNG streams alone do not prove
disjointness; this is a direct fingerprint check. This evaluation only uses
synthetic and original Montage-development workloads, never the nine
held-out instances or their extracted workloads. Random baseline uses a
deterministic per-case seed, which differs from Phase 9's single continuous
random stream, so its score is not directly the old random baseline score.

| Policy | Completed / cases | Mean makespan (s) |
|---|---:|---:|
| FCFS | 105/105 | 73.026 |
| SJF | 105/105 | 75.209 |
| independent FCFS + Min-Finish | 105/105 | 70.725 |
| independent SJF + Min-Finish | 105/105 | 74.419 |
| joint Min-Finish | 105/105 | 74.419 |
| random feasible | 105/105 | 91.413 |
| PPO 1234 best / last | 105/105 each | 67.993 / 102.586 |
| PPO 2345 best / last | 105/105 each | 73.763 / 102.084 |
| PPO 3456 best / last | 105/105 each | 68.174 / 82.138 |

No development evaluation case was truncated. On this expanded grid, the
2345 best checkpoint is **worse**, not better, than independent FCFS +
Min-Finish. Best/last results by narrow, wide, and Montage-dev topology:

| Seed | Narrow best / last (s) | Wide best / last (s) | Montage-dev best / last (s) |
|---|---:|---:|---:|
| 1234 | 80.92 / 140.49 | 58.91 / 75.45 | 56.44 / 70.29 |
| 2345 | 85.48 / 137.46 | 64.99 / 76.23 | 64.92 / 73.54 |
| 3456 | 82.50 / 99.92 | 58.68 / 69.91 | 53.69 / 65.48 |

These groups combine sizes and delays and describe a fixed development grid,
not a causal comparison of topologies. Results broken down by size, topology,
delay, policy and workload, with paired differences versus independent FCFS,
are available in `development_by_condition.csv`,
`development_paired_vs_independent_fcfs.csv` and `development_per_case.csv`.

The proposed checkpoint ordering maximizes the number of completed cases
first; for equal counts it minimizes the completed-case mean makespan;
earliest checkpoint breaks exact ties. Completed-only means are not compared
between different completion counts. `checkpoint_rank` implements the first
two components and its regression test checks completion priority. This
rule was **not** retroactively used to select Phase 9 checkpoints.

## 4. Mechanisms: evidence versus hypotheses

Verified: best-to-last fixed-set performance deteriorates for all three seeds;
the size- and topology-stratified development cases show where performance
changes. Phase 9's update performs an optimizer step for every transition in
each of four epochs, rather than one minibatch update per epoch. This implies
many sequential steps per episode; clipping the PPO objective is not an
explicit KL constraint. The historical logs do not reveal actual KL, ratio
distributions, clip fractions or critic explained variance.

Hypotheses, **not demonstrated causes**: curriculum distribution shift,
forgetting of previously learned scheduling behavior, excessive cumulative
updates, and unnormalized returns affecting critic conditioning. The
best-to-last pattern alone does not establish catastrophic forgetting,
causality, convergence, or numerical explosion. A controlled comparison
and prospective diagnostics are necessary; the earlier “textbook catastrophic
forgetting” characterization is unsupported.

`rl/phase10_diagnostics.py` provides isolated, opt-in snapshot instrumentation.
On the same stored rollout it computes raw GAE advantage summary, old/new
action probability ratio min/quantiles/mean/max, clip fraction, sampled
`mean(ratio - 1 - log_ratio)` approximate KL(old || new), entropy, optimizer
learning rate and critic explained variance
`1 - Var(return - prediction) / Var(return)`. Constant returns yield `None`.
Taking snapshots immediately before and after the full update gives aggregate
policy drift; it does not report intermediate per-step drift or stop an
update. The helper is deliberately **not wired into the Phase 9 runner**,
and no historical KL values can be reconstructed from checkpoint logs.
Tests cover known numerical values, invalid inputs, and a real rollout before
and after an update. A future Phase 10 trainer must wire and persist these
snapshots; a target-KL early stop is not justified by current evidence.

## 5. Proposed ablation and decision rules

`configs/phase10_ablation_plan.json` is a proposal, not an executable
training configuration. Use seeds 1234, 2345, 3456, 1,000 episodes each and
the same 25-episode evaluation frequency and 105-case development grid.
The paired control must use the **same new grid and completion-first
selection** as other arms; the historical Phase 9 best checkpoints selected
on the old grid are context only. Hold observations, architecture, reward,
optimizer, update count, resources and validation cases fixed:

* **A**: Phase 9 curriculum and constant learning rate 0.0003.
* **B**: stage 1 unchanged; later stages assign 25% of episodes to size 10,
  25% to uniform size 20–30, and 50% to the original stage distribution.
  Balance topology and delay, and document exact seeded allocations.
* **C**: original curriculum with linear learning-rate decay from 0.0003 to
  0.00003 over 1,000 episodes. No target-KL threshold is specified without
  prospective evidence.
* **D**: combine B and C only if their separate results justify it and after
  a further explicit decision. Keep other settings unchanged.

A–C require 9,000 training episodes plus periodic validation; D would add
3,000. Compare each arm with A using paired seed-level best and last scores,
per-case paired differences, completion and truncation counts, and full
trajectories stratified by size, topology and delay. Report each of the three
seeds; with only three, avoid claims of statistically conclusive superiority.
For a prospective *screening* criterion, require 100% completion on the
fixed development grid and lower final mean makespan than the paired A seed
in at least two of three seeds, with mean paired improvement of at least 5%;
also report best-checkpoint change and any subgroup regression. These
thresholds are design choices, not evidence of an achieved effect, and should
be approved before running. Do not select or tune using held-out data.

Use an exclusively created, unique directory per arm/run and seed under
`results/phase10_ablation`; refuse overwrite and persist configuration,
manifest, complete source hashes, pre-run Git status/commit, RNG states,
per-episode termination/truncation, diagnostics and periodic checkpoints.
The Phase 9 runner does not implement these safeguards, mixed curriculum,
decay or diagnostic logging. **No runnable ablation command exists yet**;
implement and test a separate runner after approval instead of falsely
claiming these proposed configurations can be executed now.

## 6. Reproduction and tests

From the repository root, choose a **new, nonexistent** output directory:

```powershell
python phase10_analyze.py --output results\phase10_diagnostics_reproduction
python phase10_verify_checkpoints.py --output results\phase10_diagnostics_reproduction
python phase10_summarize.py --output results\phase10_diagnostics_reproduction
python -m unittest discover -s tests
```

`phase10_analyze.py` refuses to overwrite an existing output directory;
the other two commands refuse to overwrite their output CSVs. The run used
`results\phase10_diagnostics`. The manifest's documented grid is checked
against code in regression tests; analysis reads its fixed definitions from
the script rather than automatically consuming the JSON. Phase 9 files were
read only. Figures are `phase9_instability.png` and
`development_checkpoint_sizes.png`; raw observations and additional Phase 9
figures remain available without smoothing or replacement.

The reproduction commands were run in a second isolated output directory:
the 1,260 development policy/case results were byte-identical to the first
CSV, and the 330 historical cases matched again. The complete test suite
reported **140 tests passing**. An existing PyTorch warning in
`tests/test_ppo_agent.py` was emitted.
