# Phase 9, Task 0 — Reproducibility Verification Report (Phase 7 metadata)

## Scope

Verifies the source-code and dataset SHA-256 hashes recorded in
`results/pegasus_observation_admission/run_metadata.json` (Phase 7 run,
`git_commit: bf34e1f71d125563ec2013f328965dbfefe5c3b0`, `git_dirty: true`)
against the corresponding files as they exist at commit `06b9e8f` (current
HEAD) and in the current working tree.

## Method

1. Read every `source_hashes` entry from the Phase 7 metadata file (not
   modified).
2. Recomputed SHA-256 over each referenced file's current bytes
   (`Get-FileHash -Algorithm SHA256`), with no newline translation
   (binary-safe hashing — this avoids silently masking a genuine
   line-ending discrepancy).
3. Recomputed the dataset hash using the exact same function used at
   capture time (`Envs.workflow_extractor.compute_source_hash`).
4. Confirmed with `git diff HEAD -- <files>` that the working tree is
   byte-identical to the committed blob at `06b9e8f` for every one of
   these files (empty diff, exit code 0).

## Results

| File | Recorded hash (Phase 7) | Current hash | Match |
|---|---|---|---|
| Envs/edge_cloud_simulator.py | d2fca5ce...fe341a6 | d2fca5ce...fe341a6 | YES |
| Envs/wfcommons_importer.py | 503e983b...bed34ac | 503e983b...bed34ac | YES |
| Envs/workflow_extractor.py | 104fd77b...a8d7b5da | 104fd77b...a8d7b5da | YES |
| edge_cloud_experiment.py | 91d093fa...462cd8a9 | 91d093fa...462cd8a9 | YES |
| run_montage_pilot_experiments.py | c72eec0e...80662 | c72eec0e...80662 | YES |
| run_observation_admission_experiments.py | b6a5da41...720c84ac | b6a5da41...720c84ac | YES |
| configs/edge_cloud_pegasus_c_constrained.json | a7387449...8869da66617 | a7387449...8869da66617 | YES |
| datasets/pegasus/montage.json (dataset_sha256) | dea50490...dd93092a08 | dea50490...dd93092a08 | YES |

All 8 recorded hashes match exactly (byte-for-byte; `git diff HEAD` against
these 7 tracked files returns an empty diff, so there is no line-ending
normalization effect to account for — the comparison is a strict identity,
not merely "logically equivalent").

## Interpretation of `git_dirty: true`

At the moment the Phase 7 experiment ran, the working tree had uncommitted
changes (`git_dirty: true`) relative to commit `bf34e1f7...`. Those
uncommitted changes were subsequently committed, unchanged, as part of
commit `06b9e8f` ("feat: implement independent and joint co-scheduling
evaluation") — the file contents captured by the Phase 7 hashes are
**identical** to what is now committed at HEAD. This is the expected and
benign case: `git_dirty: true` only means "not yet committed at capture
time", not "untracked changes were lost or are unaccounted for".

## Conclusion

No discrepancy was found. The Phase 7 experimental results
(`results/pegasus_observation_admission/`) are reproducible from the
current repository state: **no clean re-run is required**. This report is
additive; the original `run_metadata.json` was not modified.
