# Validation Results

## Repository and environment

- Branch at audit start: `feat/edge-cloud-co-scheduling-prototype`
- HEAD at audit start: `16501cb` (`feat: add Edge–Cloud simulator and reproducible evaluation`)
- Initial worktree: clean.
- Python: 3.12.0; pip: 26.0.1.
- Installed relevant packages included NumPy 2.4.4, pandas 3.0.2, NetworkX 3.6.1, and PyTorch 2.11.0.
- No dependency lockfile or Python dependency manifest was identified at the repository root. The environment is therefore recorded, but is not pinned by this repository.

## Unit tests

The requested command was executed before simulator changes:

```text
python -m unittest discover -s tests -v
Ran 17 tests in 1.705s
OK
```

After adding regression tests and applying the simulator corrections, the same command produced:

```text
python -m unittest discover -s tests -v
Ran 21 tests in 1.324s
OK
```

The four new tests cover infeasibility with delayed observations, simultaneous completions, pod state during transfer delay, and link failure before resource reservation.

## Historical sensitivity artifacts

The existing results were read and checked, not regenerated or overwritten.

| Artifact | Verified content |
|---|---|
| `../results/sensitivity_test50_raw.csv` | 64,000 rows: 16 scenarios × 1,000 dataset indices × 1 replicate × 4 policies. |
| `../results/sensitivity_test50_final.csv` | 128 rows: eight summary/paired-comparison rows per scenario. |
| `../results/sensitivity_run.log` | 34 lines; records all 16 scenarios and 4,000 policy/workflow runs per scenario. |
| `../npy/test_datasheet/50` | Three arrays with 1,000 entries: edges `(1000,)`, durations `(1000, 50)` float32, demands `(1000, 50, 2)` float32. |

Validation of the raw CSV found 16,000 unique scenario/workflow/replicate groups, each with exactly one row for each of `fcfs`, `sjf`, `min_finish`, and `stale_min_finish`. All 64,000 rows report `completed_tasks == task_count == 50`. At observation delay zero, stale minimum-finish exactly matches fresh minimum-finish for all 8,000 applicable workflow/scenario pairs.

Recomputed unweighted averages of each scenario's policy mean match the report to three decimals: FCFS 218.471, SJF 238.329, minimum-finish 234.974, and stale minimum-finish 251.536. These are averages across the selected scenario means, not a pooled estimate across all raw workflows.

SHA-256 fingerprints of the untouched historical outputs at audit time:

```text
sensitivity_test50_final.csv  ac7b50a2e8274b947f345b2a0d011b87ee51aa7f5f5f1c160a13eef0c48deef0
sensitivity_test50_raw.csv    727432e86aa83832006e1b776e703f012e9253beb71d92449ae5089ddfe386b8
sensitivity_run.log           b674f62782d98beab9a43c85609d53cbe314f441e9c05d0ab0bbc0782616378
```

## Harness assessment

**Policy and workload pairing.** `run_experiments()` constructs one jittered task list per dataset index and replicate, then supplies it to all four policies. Each policy gets a fresh simulator instance. FCFS, SJF, and fresh minimum-finish receive `observation_delay=0`; only stale minimum-finish receives the configured delay. Thus the archived sensitivity comparison is paired on workload and replicate, but isolates delayed observations to one policy. Current code verifies full task completion and checks that every node's CPU and memory return to capacity after each policy run.

**Seeds and replication.** The log and raw data show base seed 2300, one replicate, and 1,000 test-array indices. The run used `duration_jitter=0.0`, so the seed does not generate variation in task durations; it is recorded and also seeds deterministic bootstrap resampling. The sensitivity run is therefore a deterministic paired sweep over the stored DAGs, not a replicated stochastic experiment. Bootstrap intervals resample the 1,000 workflow rows within a scenario and are descriptive of this sample.

**Dataset provenance.** The loader reads the committed NumPy arrays directly by integer index and injects a uniform, caller-supplied payload size on every dependency edge. The repository does not establish the arrays' source, generator version/seed, sampling procedure, or that `test_datasheet` is an independently sampled or officially held-out split. The test label must not be interpreted as proof of out-of-sample provenance.

**Metric meanings and limitations.**

- `makespan` is the maximum task finish time.
- `communication_delay` sums modeled per-dependency latency plus payload/bandwidth; the task start release includes that delay.
- `transferred_bytes` sums payloads only when the modeled delay is non-zero. The network has no shared bandwidth contention.
- CPU and memory utilization integrate task requests over compute runtime and divide by node capacity × makespan. Time reserved while waiting for data is not counted as compute utilization.
- `stale_observation_decisions` also increments for decisions made after the last refresh, not solely for a decision proven to be changed by stale data. Actual-state filtering further limits the meaning of this metric; see the observation-model proposal.

The inputs are abstract units and configured assumptions, not measurements from an edge/cloud deployment. The experiment is evidence of this simulator's response to the selected grid, not evidence of live Kubernetes behavior or a general policy ranking.

**Reproducibility caveat.** The recorded report command writes its summary to `results/sensitivity_test50.csv`, while the listed preserved summary is `../results/sensitivity_test50_final.csv`. The recorded log does not include an output filename, repository revision, dependency lock, or array checksums. The current artifacts' fingerprints are included above, but this metadata gap means the exact archival command-to-file lineage cannot be proven from the artifacts alone.

## Preservation

No experiment output was regenerated during this audit. The original summary, raw CSV, run log, figures, and dataset arrays remain the historical baseline. The simulator fixes are validated by tests but have not been used to replace those historical results.
