# Next Implementation Plan

This plan continues the existing Edge–Cloud prototype. It does not restart the project, train an RL agent, or alter the historical experiment artifacts.

## Completed in this audit

1. Reproduced the original 17-test result in the current Python environment.
2. Added bounded reproductions and regression tests for the five simulator concerns.
3. Corrected permanent infeasibility handling, same-time completion processing, delayed pod state/transfer events, and resource mutation on missing-link failure.
4. Re-ran the suite successfully with 21 tests.
5. Checked the 16-scenario sensitivity CSVs and documented the harness, data limitations, and observation-model boundary.

## Recommended next work

1. **Freeze the historical baseline.** Keep the existing summary/raw CSVs, log, figures, and dataset files unchanged. Record the HEAD revision, dependency versions, command line, dataset checksums, and exact output paths in a run manifest for every new run.
2. **Approve observation/admission semantics.** Decide whether a rejected placement is immediately visible to the policy and whether it consumes a scheduling decision or advances time. This choice changes the MDP/POMDP and must be fixed before implementation.
3. **Implement a separate observation model.** Add candidate generation from observed state and an atomic admission check against actual state as specified in `OBSERVATION_MODEL_PROPOSAL.md`. Keep the existing historical mode available and do not redefine `stale_min_finish` in place.
4. **Validate the transition model.** Test optimistic and pessimistic stale snapshots, admission failures, simultaneous events, no-progress termination, resource invariants, and zero-delay equivalence. Include exact trace and metric assertions.
5. **Harden the experiment harness.** Record the commit, Python/dependency versions, dataset checksums/provenance, scenario axes, seed, replicate, jitter, per-policy observation settings, and output filenames. Make the dataset split provenance explicit or avoid calling it held out.
6. **Run a controlled comparison.** Re-run the existing 16-cell grid with the new semantics into new filenames, using the same workflow indices and deterministic pairing. Report both raw paired differences and rejection-related metrics; do not replace the historical CSVs.
7. **Only then prepare RL integration.** Define the observation/action/reward contract, baselines, training/evaluation splits, and reproducibility protocol after the simulator and admission semantics are validated. RL training is outside the completed work and requires a separate explicit task.

No commit, push, PR update, merge, or RL training has been performed.
