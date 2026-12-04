# Phase 10D — Final held-out scientific evaluation

Frozen C_decay checkpoints from seeds 1234/2345/3456 (episodes 575/225/550) were evaluated without training or tuning. All 3078 evaluations covered 38 unique extracted workflows from nine source executions across three workflow families, three infrastructure configurations, three observation delays and nine policies. Actual DAG sizes were 10, 20, 26, 30, 40 and 50 tasks.

Completed: 3078; failures: 0; truncated: 0. Execution commit: `47620614b888caa6df4ce7be4a97a2f99cb70787`. The initial tree was clean. Protocol, source, configuration, checkpoint, model-parameter and dataset hashes were verified, and 522 historical result files remained unchanged. All 191 regression tests passed before execution.

**Metric coverage is PARTIAL:** observation waiting time is unavailable for all cases. The RL environment never increments the simulator's waiting-time counter; raw zeros are therefore not evidence of zero waiting. Raw files remain unchanged, while analysis marks this metric null/unavailable and retains the raw field. No runner change, retraining or held-out rerun was performed.

The descriptive mean across all three frozen PPO seeds was 106.560 s (equal-source-instance macro mean: 122.076 s). The fixed FCFS + Min-Finish reference averaged 91.412 s. Aggregate relative makespan reduction was -16.571%, whereas mean per-case relative reduction was -16.799%. These are different estimands.

The three-seed descriptive average underperformed all five fixed heuristics and outperformed random scheduling. None of the individual PPO seeds improved aggregate makespan over the fixed FCFS + Min-Finish reference. No favorable seed is selected after testing.

| Policy | Mean (s) | Median (s) | Sample SD (s) | IQR (s) |
|---|---|---|---|---|
| FCFS | 95.956 | 82.416 | 85.988 | 105.840 |
| SJF | 102.879 | 82.832 | 92.337 | 119.240 |
| FCFS + Min-Finish | 91.412 | 80.617 | 80.151 | 102.157 |
| SJF + Min-Finish | 102.131 | 80.915 | 95.390 | 128.008 |
| Joint Min-Finish | 102.159 | 80.915 | 95.386 | 128.008 |
| Random feasible | 124.821 | 90.201 | 105.529 | 153.186 |
| PPO 1234 | 102.353 | 82.629 | 91.991 | 115.503 |
| PPO 2345 | 122.416 | 87.606 | 110.992 | 174.620 |
| PPO 3456 | 94.911 | 83.339 | 84.746 | 101.966 |

Family-specific aggregate reductions relative to the fixed reference: 1000genome: -30.434%; epigenomics: -6.132%; montage: -2.228%.

Across seeds, the sample SD of global mean makespans was 14.227 s. PPO was worse in 561, equal in 228 and better in 237 of 1026 paired seed-condition comparisons against the fixed reference. The averaged seed result is not an ensemble scheduling policy.

Measured neural policy computation was 0.8413 ms/decision versus 0.0153 ms/decision for the reference. The evaluation loop took 269.232 s, including campaign I/O and provenance checks but excluding initial loading and finalization. This real computational time is distinct from simulated workflow makespan.

These are scientific simulation results, not a real Kubernetes deployment. Trace runtimes and payloads are recorded, while CPU/memory demands are synthetic. Overlapping subgraphs and repeated conditions are dependent; the nine source executions are the principal provenance groups. Only three source instances per family and three PPO seeds are available. Naturally pessimistic observations do not test optimistic resource estimates. No convergence, global optimality, catastrophic forgetting or unsupported statistical significance is claimed. No post-test model selection or tuning was performed.
