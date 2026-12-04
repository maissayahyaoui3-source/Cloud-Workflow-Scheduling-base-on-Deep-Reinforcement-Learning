# English scientific captions

## 01_distribution_fixed_C_delay5_compact

Held-out simulated makespan distributions by actual DAG size. Fixed C_constrained; observation delay = 5 s. Data: original Phase 10D case records, with identical conditions for all methods. Boxes show Q25–Q75, horizontal lines medians, white diamonds arithmetic means, and whiskers the most extreme observations within 1.5 IQR; every actual observation is shown once with deterministic horizontal jitter, including outliers. Panel n is the number of observations per method; workflow counts denote distinct fingerprints, not independent source executions. PPO mean* is the per-condition arithmetic mean across all three frozen seeds, not an ensemble policy. There are nine original source executions; overlapping subgraphs and repeated conditions are dependent. No observations were manufactured. Different panels use separate zero-based y scales.

## 01_distribution_fixed_C_delay5_all9

Held-out simulated makespan distributions by actual DAG size. Fixed C_constrained; observation delay = 5 s. Data: original Phase 10D case records, with identical conditions for all methods. Boxes show Q25–Q75, horizontal lines medians, white diamonds arithmetic means, and whiskers the most extreme observations within 1.5 IQR; every actual observation is shown once with deterministic horizontal jitter, including outliers. Panel n is the number of observations per method; workflow counts denote distinct fingerprints, not independent source executions. All three frozen PPO seeds are shown individually. There are nine original source executions; overlapping subgraphs and repeated conditions are dependent. No observations were manufactured. Different panels use separate zero-based y scales.

## 01_distribution_pooled_compact

Held-out simulated makespan distributions by actual DAG size. Pooled A/B/C × delays 0/5/20 s; repeated conditions. Data: original Phase 10D case records, with identical conditions for all methods. Boxes show Q25–Q75, horizontal lines medians, white diamonds arithmetic means, and whiskers the most extreme observations within 1.5 IQR; every actual observation is shown once with deterministic horizontal jitter, including outliers. Panel n is the number of observations per method; workflow counts denote distinct fingerprints, not independent source executions. PPO mean* is the per-condition arithmetic mean across all three frozen seeds, not an ensemble policy. There are nine original source executions; overlapping subgraphs and repeated conditions are dependent. No observations were manufactured. Different panels use separate zero-based y scales.

## 01_distribution_pooled_all9

Held-out simulated makespan distributions by actual DAG size. Pooled A/B/C × delays 0/5/20 s; repeated conditions. Data: original Phase 10D case records, with identical conditions for all methods. Boxes show Q25–Q75, horizontal lines medians, white diamonds arithmetic means, and whiskers the most extreme observations within 1.5 IQR; every actual observation is shown once with deterministic horizontal jitter, including outliers. Panel n is the number of observations per method; workflow counts denote distinct fingerprints, not independent source executions. All three frozen PPO seeds are shown individually. There are nine original source executions; overlapping subgraphs and repeated conditions are dependent. No observations were manufactured. Different panels use separate zero-based y scales.

## 02_normalized_random

Normalized held-out makespan by actual task count, using Random feasible as reference. Data: Phase 10D original records; all A/B/C and 0/5/20 s conditions pooled and identically paired. Panel (a) is mean(M_policy)/mean(M_reference); panel (b) is mean(M_policy,i/M_reference,i). PPO mean* averages the three frozen seeds within each condition before normalization and is not an ensemble. Values below one favor the displayed method. No uncertainty or independence of repeated conditions is implied.

## 02_normalized_fcfs_mf

Normalized held-out makespan by actual task count, using Independent FCFS + Min-Finish as reference. Data: Phase 10D original records; all A/B/C and 0/5/20 s conditions pooled and identically paired. Panel (a) is mean(M_policy)/mean(M_reference); panel (b) is mean(M_policy,i/M_reference,i). PPO mean* averages the three frozen seeds within each condition before normalization and is not an ensemble. Values below one favor the displayed method. No uncertainty or independence of repeated conditions is implied.

## 03_utilization_montage_cluster

Event-driven active CPU and memory utilization for montage/montage-chameleon-2mass-005d-001/target30 (30 tasks), C_constrained, delay 5 s; cluster capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records and fingerprint-verified synthetic task demands, no policy replay. U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. Tasks are active on [start,finish), not on pre-execution reservation intervals. Selection uses median DAG depth proximity then identifier, never policy performance. This single dependent case is illustrative, not an average or a causal explanation.

## 03_utilization_montage_edge_cloud

Event-driven active CPU and memory utilization for montage/montage-chameleon-2mass-005d-001/target30 (30 tasks), C_constrained, delay 5 s; edge, cloud capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records and fingerprint-verified synthetic task demands, no policy replay. U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. Tasks are active on [start,finish), not on pre-execution reservation intervals. Selection uses median DAG depth proximity then identifier, never policy performance. This single dependent case is illustrative, not an average or a causal explanation.

## 03_utilization_epigenomics_cluster

Event-driven active CPU and memory utilization for epigenomics/epigenomics-chameleon-hep-1seq-50k-001/target30 (30 tasks), C_constrained, delay 5 s; cluster capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records and fingerprint-verified synthetic task demands, no policy replay. U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. Tasks are active on [start,finish), not on pre-execution reservation intervals. Selection uses median DAG depth proximity then identifier, never policy performance. This single dependent case is illustrative, not an average or a causal explanation.

## 03_utilization_epigenomics_edge_cloud

Event-driven active CPU and memory utilization for epigenomics/epigenomics-chameleon-hep-1seq-50k-001/target30 (30 tasks), C_constrained, delay 5 s; edge, cloud capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records and fingerprint-verified synthetic task demands, no policy replay. U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. Tasks are active on [start,finish), not on pre-execution reservation intervals. Selection uses median DAG depth proximity then identifier, never policy performance. This single dependent case is illustrative, not an average or a causal explanation.

## 03_utilization_1000genome_cluster

Event-driven active CPU and memory utilization for 1000genome/1000genome-chameleon-10ch-100k-001/target30 (26 tasks), C_constrained, delay 5 s; cluster capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records and fingerprint-verified synthetic task demands, no policy replay. U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. Tasks are active on [start,finish), not on pre-execution reservation intervals. Selection uses median DAG depth proximity then identifier, never policy performance. This single dependent case is illustrative, not an average or a causal explanation.

## 03_utilization_1000genome_edge_cloud

Event-driven active CPU and memory utilization for 1000genome/1000genome-chameleon-10ch-100k-001/target30 (26 tasks), C_constrained, delay 5 s; edge, cloud capacity-weighted aggregation. Data: original Phase 10D start/finish/placement records and fingerprint-verified synthetic task demands, no policy replay. U(t)=100 sum_running demand / sum of static node capacities, including idle nodes in the denominator. Each curve ends at its own makespan T; the table gives T and exact time-weighted averages over [0,T]. Tasks are active on [start,finish), not on pre-execution reservation intervals. Selection uses median DAG depth proximity then identifier, never policy performance. This single dependent case is illustrative, not an average or a causal explanation.

## 04_random_utilization

Random feasible active cluster utilization for the same three representative workflows used in Figure 03. Original Phase 10D records and original frozen per-case random seeds, C_constrained and delay 5 s. Shaded event-step areas sum running demands over total cluster capacity. Dashed lines are exact own-makespan time-weighted averages, not aggregate Phase 10D active-node percentages. CPU and memory use separate capacities. The selected workflows and seeds are listed in selected_workflows.json and utilization_summary.csv. Random is not assumed to have lower utilization or worse makespan in every case.

## 05_controlled_ablations

Phase 10C controlled PPO ablations on the corrected 32-workflow development grid, three delays and C_constrained (96 conditions per checkpoint), seeds 1234/2345/3456. A_control uses the original curriculum and constant learning rate; B_mixed changes the curriculum; C_decay changes learning-rate decay only. (a) Final episode-1000 means paired by training seed; (b) intervention-minus-A differences for each fingerprint after averaging its three delays, 32 points per seed/arm; (c) final-minus-best development mean; (d) median of the final nine checkpoint means (episodes 800–1000). Dashed green lines show the fixed FCFS + Min-Finish mean. These are not MCTS ablations and contain no held-out outcomes. B_mixed failed the predefined screening; C_decay passed development screening but its final mean does not beat the strongest heuristic.

## 06_learning_curves

Original Phase 10C development-validation curves, with no smoothing or retraining. Each point is the mean of the same 96 corrected validation conditions at episodes 25,50,...,1000; curves show all three seeds separately for A_control, B_mixed and C_decay. The heuristic reference is fixed. Repeated checkpoint evaluations are dependent; lower validation means do not establish convergence or guarantee held-out superiority.

## 07_pressure_delay_family

Held-out makespan sensitivity to (a) infrastructure capacity, (b) naturally pessimistic observation delay and (c) scientific workflow family. Original Phase 10D evaluations; each bar pools the other approved conditions with equal condition weights. PPO mean* is the descriptive mean of three frozen seeds per condition, not an ensemble. All methods use identical conditions within each panel/group. Family groups have different size/runtime compositions; bars are descriptive, not isolated causal family effects.

## 08_placement_communication

Placement and communication on all 342 held-out conditions per policy. (a) Mean per-case Edge task fraction, with Cloud as its complement (not a pooled task-count ratio); (b) mean per-case sum of simulated dependency transfer delays; (c) mean per-case transferred payload in decimal MB. All three PPO seeds are shown. Communication sums are not critical-path durations, network congestion measurements or real Kubernetes traffic. Original Phase 10D records, no new execution.

## 09_computation_overhead

Measured software overhead in the single Phase 10D campaign on a shared CPU. (a) Total measured policy computation divided by total decisions; (b) arithmetic mean of per-case simulation wall time. Logarithmic axes are explicitly marked. Policy time includes feature construction and tensor conversion but excludes environment reset/step; simulation wall time includes reset/step but excludes checkpoint loading, hashes and output I/O. These real times are distinct from simulated makespan. All 342 cases per policy; fixed method order, no dedicated hardware timing replication.

## 10_heldout_paired_improvements

Paired held-out relative makespan reductions versus the predefined Independent FCFS + Min-Finish reference, shown for every frozen PPO seed and workflow family. Each point is 100(1−M_PPO,i/M_ref,i) for the same fingerprint, infrastructure and delay; positive favors PPO. Original Phase 10D records, 342 conditions per seed. Boxes show median and IQR with 1.5-IQR whiskers; all original points are shown with deterministic jitter, without manufacturing independent samples. Overlapping subgraphs and repeated conditions are dependent.
