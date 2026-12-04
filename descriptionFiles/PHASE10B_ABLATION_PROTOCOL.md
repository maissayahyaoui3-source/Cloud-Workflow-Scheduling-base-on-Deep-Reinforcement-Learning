# Phase 10B controlled PPO stabilization protocol

Status: implementation and bounded smoke validation only. The full A-C
campaign is not authorized by this protocol and must not start before explicit
approval of the proposed matrix and validated code.

## Ablations

The definitions below preserve `configs/phase10_ablation_plan.json`.

| Arm | Intervention | Held fixed |
|---|---|---|
| A_control | Phase 9 curriculum; constant learning rate 0.0003. | Existing PPO architecture, rewards, optimizer, update epochs, resources, observation-delay cycle, evaluation set, and baseline definitions. |
| B_mixed | Stage 1 is unchanged. For stages 2 and 3, allocate 25% of episodes to exactly 10 tasks, 25% to an inclusive uniform integer draw from 20–30 tasks, and 50% to the original stage's uniform integer size distribution. Constant learning rate 0.0003. | All A settings except the specified later-stage workload allocation. |
| C_decay | Original Phase 9 curriculum; linear learning-rate decay from 0.0003 to 0.00003 over 1,000 episodes. | All A settings except the learning-rate schedule. The first update uses 0.0003 and the final scheduled update uses 0.00003. |

Arm D is not implemented or included: the existing plan makes it conditional
on separate B/C evidence and a further approval.

The plan's B definition has an implementation detail worth making explicit:
the original Stage 2 distribution is already uniform over sizes 20–30, so
the requested mixture is mathematically 25% size-10, 75% size-20–30 during
that stage. It remains recorded as the specified 25/25/50 allocation so its
provenance is not rewritten. Stage 3 mixes the specified groups with its
original uniform 10–50 distribution. Stage sizes (300 and 500 episodes) are
divisible by four, allowing exact allocation counts. The seeded manifest
records every workload fingerprint, topology, delay, and resulting size.
Within each B allocation group topology is balanced to within one episode
and delay counts are balanced to within one episode. Stage 1 uses the
unchanged Phase 9 order.

Each PPO update uses one independent episode and its exact sampling-time
candidate feature tensors/order. Thus GAE does not span reset boundaries.
Truncation bootstraps from the value of the final observation; terminal
episodes bootstrap with zero. This preserves the current update structure;
larger multi-episode rollout batches are not part of A-C.
Policy/value loss, entropy, sampled approximate KL, clip fraction, and
pre-clipping gradient norm are averaged over every transition in every PPO
epoch for that update. Learning rate, rollout transition count, and terminal
episode count are recorded once per update.

## Validation and checkpoint ranking

Training validation uses the canonical-fingerprint-deduplicated, fixed
development grid: 32 unique workflows and 96 workflow-delay cases, at delays
0, 5, and 20 seconds. It contains synthetic workflows and Montage development
subgraphs only. The nine held-out scientific instances remain untouched.
All arms use deterministic PPO evaluation and the same six policies
(FCFS, SJF, independent FCFS + Min-Finish, independent SJF + Min-Finish,
joint Min-Finish, and per-case seeded random feasible).

Before any full campaign, the following are reported for every seed and arm:

1. Best fixed-validation mean makespan, with checkpoint ranking by completed
   case count first, then completed-case mean makespan, then earliest tie.
2. Final fixed-validation mean makespan and completion/truncation counts.
3. Median validation mean over the final nine checkpoints (episodes
   800, 825, ..., 1000); a single best checkpoint is not sufficient evidence
   of sustained performance.
4. Best-to-final degradation in seconds and as
   `100 * (final - best) / best`; report completion counts alongside means.
5. Paired final-checkpoint improvement against the strongest heuristic
   baseline, chosen once from the corrected-grid baseline means, using the
   identical workload-delay pairs.
6. Cross-seed mean, sample standard deviation, and range for seed-level final
   means. With three seeds, results are descriptive and not a claim of
   statistically conclusive superiority.
7. Training and validation completion and truncation rates, environment
   transitions, episode count, PPO update count, elapsed wall time, and
   transitions per second.

The predeclared screening rule from the existing plan is retained: require
100% corrected-grid completion, lower final mean makespan than paired A in at
least two of three seeds, and at least 5% mean paired improvement. A
stability claim additionally requires the median of the final nine
validation checkpoints to improve over paired A in at least two of three
seeds and no worsening of completion. Best-to-final degradation and
subgroup regressions remain reported even if screening thresholds are met.
No claim of catastrophic forgetting follows from these criteria alone.

## Reproducibility and execution gate

The isolated runner requires explicit experiment selection and at least one
episode or transition budget. Each seed writes to a new directory under
`results/phase10_ablations/`, captures Git/source/config/workload hashes
before training, saves best/last checkpoints, and records update- and
episode-level diagnostics. `--require-clean` rejects any initially dirty
working tree **once, before the campaign creates any output**. Each CLI
invocation creates an exclusive `campaign_<UTC>_<id>` directory; each arm/seed
creates its own exclusive subdirectory inside it.

`rl/experiment_provenance.py` captures the initial commit, raw porcelain
status, and SHA-256 hashes of repository Python sources, configuration files,
and Git attribute/ignore rules. Before each run and after execution it verifies
the initial commit and hashes again. All unexpected Git changes are errors;
only exact output paths written through the current campaign's hashed ledger
are authorized. Existing results are never implicitly excluded. Modification
or deletion of an already-written output is an error too. Non-strict mode
explicitly warns about initial dirtiness and fingerprints existing dirty
files; it is not a substitute for the strict final gate.

`campaign_metadata.json` records the true pre-campaign snapshot. Per-run
metadata records both that snapshot and the true pre-run snapshot, which
normally is dirty because the campaign metadata and preceding runs already
exist. The per-run `working_tree_clean_before_execution` flag is **not**
forced to true. `run_summary.json` records the post-training status before
its own write; `campaign_state.json` records status after run summaries.
Its `output_sha256_before_state_write` intentionally describes the ledger
before the state file's own write, avoiding a self-referential hash.

Only generated Python caches (`__pycache__/`, `*.pyc`) are added to
`.gitignore`. Previously tracked cache files remain tracked and unchanged;
experimental outputs are not ignored.

The full proposed matrix is A_control, B_mixed, and C_decay, each with seeds
1234, 2345, and 3456, 1,000 episodes per seed, deterministic evaluation
every 25 episodes, and the same 96 fixed validation cases. That is 9,000
training episodes total. This matrix is a proposal only and must be approved
before it is invoked.

## Final execution gate verification

The reviewed runner at commit `acc25c810611b41cd9d83f42b9dde2ff821e0a6d`
was reproduced in a disposable local sparse checkout of that existing
commit, without creating any commit or materializing held-out workflows.
Initial `git status --porcelain` was empty. The bounded command below
completed the first one-episode run and exited with code 1 before the second
run, raising `Strict clean-tree mode requires an initially clean Git working
tree`:

```powershell
python -B run_phase10_ablations.py --experiments A_control B_mixed --seeds 1234 --max-episodes 1 --require-clean
```

In that disposable checkout `core.autocrlf=false` and `core.eol=lf` were
needed to retain the committed Montage-development JSON bytes. Initial
attempts using Windows newline conversion failed earlier on the existing
raw dataset hash check; no dataset or hash was changed to bypass it.
This is a checkout portability limitation, not an ablation change.

Regression tests use disposable sparse checkouts of existing commits and
never create commits. They exercise clean campaign startup, consecutive
arm/seed dispatch, expected outputs, source/configuration/commit mutation,
initial dirtiness, unauthorized files, and preservation of old results.
The numerical comparison tests use explicitly synthetic fixture scores,
not reconstructed historical diagnostics.

The read-only analysis CLI calculates all predeclared comparison metrics
from saved artifacts:

```powershell
python -B analyze_phase10_ablations.py --runs <A-run-directory> <B-run-directory> <C-run-directory> --output <new-analysis-json>
```

It rejects duplicate arm/seed entries, different source/configuration or
validation hashes, different baselines, and unpaired validation cases.
Best-to-final degradation is not compared across incomplete sets. The
final-nine-checkpoint median is unavailable unless all nine scheduled
checkpoints (800 through 1000) complete the fixed grid; smoke runs cannot
satisfy the full-campaign screening criteria. Cross-seed standard deviation
is unavailable with fewer than two complete seeds.

After explicit approval and a commit containing these gate corrections,
run the same bounded multi-run command above from a genuinely clean tree.
This corrected committed-source smoke remains a mandatory gate; no
9,000-episode campaign is authorized by this document.

Gate-fix validation before that approval:

```text
python -B -m unittest discover -s tests
Ran 168 tests in 65.746s
OK
Exit code: 0
```

The read-only analysis CLI also completed on the three existing one-episode
A/B/C smoke runs (exit code 0), writing only a new session artifact. Their
final-nine-checkpoint medians, cross-seed standard deviations and campaign
screening outcomes remain unavailable, as required for insufficient evidence.
All 31 ignored, untracked Python caches have the current interpreter's
bytecode magic/header; the 12 previously tracked caches remain unchanged.
No historical results or experimental configurations were modified.
