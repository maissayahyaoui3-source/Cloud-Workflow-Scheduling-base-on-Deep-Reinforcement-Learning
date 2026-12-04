# Phase 10D — Rapport scientifique final held-out

## 1. Objectifs et périmètre

Évaluer une seule fois la généralisation des trois checkpoints C_decay sélectionnés uniquement sur development-validation. Aucun training, tuning, nouvelle seed, changement de modèle, last-checkpoint sensitivity, GCN, MCTS ou D_combined n'a été exécuté. Chapter 4 reste inchangé.

## 2. Sélection figée et protocole

Commit d'exécution : `47620614b888caa6df4ce7be4a97a2f99cb70787`. SHA-256 du protocole approuvé : `c0a145c0ef3f6c2e8372f64b271de997cf72d9e3a028d4e379cb82d3f1833a6c`. Le contrôle strict du clean tree est intégré à `--execute`.

Règle prédéfinie : maximum completion count, minimum mean development makespan, earliest checkpoint en cas d'égalité. Les trois seeds sont conservées sans sélection favorable après test.

| Seed | Épisode | Development mean (s) | Checkpoint SHA-256 |
|---|---|---|---|
| 1234 | 575 | 77.254 | 3284c4fcc1ee57cae6f90d6874ec2f3a4911f7e65e55c4901b2b700e26f95f19 |
| 2345 | 225 | 73.834 | 8efad13ed355df0da9fb97dcb794334f61b7c7aa00e891fac181f89e43b83855 |
| 3456 | 550 | 72.537 | 93da7ef1946ee46e8241010aa4902222c7e20bfa23b03b2c210ec64107432f5c |

Architecture ActorCritic et hyperparameters complets : manifest `final_model_selection.json` du gate. Pair MLP 26→64→64, actor 64→1, critic mean-pooling 68→64→1. Feature normalization fixe, aucune statistique apprise sur held-out. Inférence deterministic argmax, `eval()`, `inference_mode()` et gradients désactivés ; model parameter hashes vérifiés avant/après chaque cas.

## 3. Provenance et diversité

Neuf source executions WfCommons/Pegasus : trois Montage, trois Epigenomics et trois 1000Genome. 45 entrées historiques ne sont pas 45 exécutions indépendantes : 44 extractions valides, une omission Epigenomics 41→50, six aliases exacts supprimés, 38 workloads uniques. Les targets 30/40/50 1000Genome produisent les mêmes 26 tâches par instance ; option A approuvée avant performance : garder un DAG réel de taille 26 par source.

Distribution des tailles réelles : {10: 9, 20: 9, 26: 3, 30: 6, 40: 6, 50: 5}. Montage 15, Epigenomics 14, 1000Genome 9. Les subgraphs d'une même source se recouvrent ; les neuf filenames + SHA-256 définissent les groupes de provenance, pas le champ générique workflow name.

Original source URLs, dataset hashes, extraction provenance, task IDs, dependencies et payloads sont préservés dans dataset_audit.json et source_execution_identifiers.json du gate. Pas de téléchargement. Les runtimes et shared-file payloads proviennent des traces ; CPU/memory demands sont synthétiques default-synthetic-v1 (Uniform 0.5–4, seed 7). Extraction seed 1. Les dépendances internes sont conservées ; les boundary inputs sont supposés disponibles à t=0 sans transfert externe.

Séparation vérifiée face à 4 877 fingerprints training/development : aucun fingerprint identique. Cela n'établit pas l'indépendance statistique des subgraphs internes ni l'absence de toute similarité structurelle.

## 4. Matrice expérimentale et équité

38 workloads × 3 infrastructures A_generous/B_intermediate/C_constrained × délais 0/5/20 s × 9 policies = **3 078 évaluations**, 342 conditions appariées par policy. Static feasibility auditée avant exécution. Aucun cas retiré en fonction de sa performance. FCFS, SJF, Independent FCFS + Min-Finish, Independent SJF + Min-Finish, Joint Min-Finish, Random feasible et trois PPO. Les adapters existants sont réutilisés sans nouvelle définition d'algorithme.

Fresh environment par évaluation ; observed_only_admission, max_decisions=5000, max_advance_steps=100000. Les random per-case seeds sont figées par SHA-256(fingerprint, configuration, delay), une réalisation random par condition. Le candidat n'utilise que static compatibility et observed resources ; actual dynamic resources uniquement à l'admission.

## 5. Exécution, intégrité et reproductibilité

Commande exacte :

```powershell
python -B run_phase10_heldout_evaluation.py --execute --protocol results\phase10_heldout_gate\20261204T153948128246Z_d7ea140a\evaluation_protocol.json --approved-protocol-sha256 c0a145c0ef3f6c2e8372f64b271de997cf72d9e3a028d4e379cb82d3f1833a6c
```

Régression pré-exécution : `python -B -m unittest discover -s tests` : **191/191**, 94.024 s, exit 0. Le smoke approuvé reste celui de development uniquement : 162/162 complets ; aucune nouvelle sélection sur held-out.

Exécution : 3078 attempted, 3078 completed, 0 failed, 0 truncated. 522 fichiers historiques inchangés. CampaignGuard valide, 3082 outputs autorisés ; modèles, sources, configs, datasets, protocole, manifest et random seeds conformes. Matrice appariée complète sans duplicat policy-condition. Missing metrics : 0 ; non-finite metrics : 0.

**Limitation d'instrumentation détectée pendant le contrôle sémantique post-campagne : `observation_wait_time` est unavailable sur les 3 078 évaluations.** Les JSON bruts contiennent 0.0, mais `EdgeCloudSchedulingEnv._auto_advance_until_decidable_or_done` appelle `sim._advance()` sans incrémenter `sim._observation_wait_time`. L'incrément existe uniquement dans le chemin monolithique `EdgeCloudSimulator.run`, non utilisé ici. Les zéros bruts sont conservés sans modification et ne sont pas interprétés comme une absence d'attente. L'analyse expose `raw_observation_wait_time=0.0` et `observation_wait_time=null` (champ CSV vide), avec statut explicite. Les makespans, délais configurés et autres métriques restent exploitables. Aucune source approuvée modifiée, aucune réexécution held-out. Références : `Envs/edge_cloud_rl_env.py:164-188,304-305` ; `Envs/edge_cloud_simulator.py:338-345`.

L'analyse initiale non livrée du même identifiant est conservée par souci de non-écrasement. Le présent dossier `_reviewed` fait autorité ; il corrige l'interprétation de ce compteur, pas les résultats bruts.

Le working tree initial était propre. Le statut final est non propre uniquement à cause des nouveaux outputs autorisés ; ceci n'est pas une contamination pré-exécution. Le statut exact avant/après, les hashes et le ledger sont dans integrity_verification.json. Aucun commit/push automatique ; aucun fichier historique ou source de simulation modifié.

Temps boucle finale (I/O et guard compris, hors chargement initial/finalisation) : 269.232 s. Somme simulation wall-clock par cas : 35.290 s. Somme policy computation : 23.864 s. Durée totale du processus mesurée par PowerShell : 284.309 s (chargement, intégrité initiale/finale et démarrage Python compris), exit 0. Ces durées réelles ne sont pas des makespans simulés.

## 6. Statistiques et résultats globaux

Makespans calculés uniquement sur workflows complets ; tous les outcomes restent dans les dénominateurs. SD = sample standard deviation (ddof=1). IQR = Q75−Q25, quantiles par interpolation linéaire. Macro = moyenne à poids égal des moyennes des neuf source instances ; pooled = poids égal des 342 conditions. Les 3 078 évaluations ne sont pas 3 078 observations IID. Pas de p-values, pas de confidence intervals et aucune affirmation de statistical significance. Les trois seeds sont répétitions d'apprentissage, pas nouvelles source executions.

| Policy | Complete | Mean s | Median s | SD s | IQR s | Source macro s |
|---|---|---|---|---|---|---|
| FCFS | 342/342 | 95.956 | 82.416 | 85.988 | 105.840 | 107.777 |
| SJF | 342/342 | 102.879 | 82.832 | 92.337 | 119.240 | 117.082 |
| FCFS + Min-Finish | 342/342 | 91.412 | 80.617 | 80.151 | 102.157 | 102.085 |
| SJF + Min-Finish | 342/342 | 102.131 | 80.915 | 95.390 | 128.008 | 116.697 |
| Joint Min-Finish | 342/342 | 102.159 | 80.915 | 95.386 | 128.008 | 116.727 |
| Random feasible | 342/342 | 124.821 | 90.201 | 105.529 | 153.186 | 144.286 |
| PPO 1234 | 342/342 | 102.353 | 82.629 | 91.991 | 115.503 | 116.173 |
| PPO 2345 | 342/342 | 122.416 | 87.606 | 110.992 | 174.620 | 143.399 |
| PPO 3456 | 342/342 | 94.911 | 83.339 | 84.746 | 101.966 | 106.655 |

### Comparaisons appariées — chaque seed face aux six baselines

**Aggregate reduction** = 100×(1−mean(PPO)/mean(Baseline)). **Mean case reduction** = mean[100×(1−PPO_i/Baseline_i)]. Ces deux estimands ne sont pas interchangeables. Δ = PPO−baseline (s), négatif favorable à PPO. Better/equal/worse utilise une tolérance de 1e−9 s. Baseline de makespan nul : réduction relative undefined, jamais remplacée par zéro.

| PPO seed | Baseline | Pairs | B/E/W | Mean Δ s | Aggregate % | Mean case % |
|---|---|---|---|---|---|---|
| 1234 | FCFS | 342 | 113/54/175 | 6.396 | -6.666 | -14.553 |
| 1234 | SJF | 342 | 126/57/159 | -0.526 | 0.511 | -9.263 |
| 1234 | FCFS + Min-Finish | 342 | 79/47/216 | 10.941 | -11.968 | -18.155 |
| 1234 | SJF + Min-Finish | 342 | 121/64/157 | 0.222 | -0.218 | -11.640 |
| 1234 | Joint Min-Finish | 342 | 122/64/156 | 0.194 | -0.189 | -11.609 |
| 1234 | Random feasible | 342 | 261/4/77 | -22.468 | 18.000 | 15.571 |
| 2345 | FCFS | 342 | 102/64/176 | 26.459 | -27.574 | -25.694 |
| 2345 | SJF | 342 | 118/63/161 | 19.537 | -18.990 | -17.999 |
| 2345 | FCFS + Min-Finish | 342 | 76/61/205 | 31.003 | -33.916 | -29.342 |
| 2345 | SJF + Min-Finish | 342 | 95/56/191 | 20.285 | -19.862 | -20.802 |
| 2345 | Joint Min-Finish | 342 | 95/56/191 | 20.256 | -19.828 | -20.766 |
| 2345 | Random feasible | 342 | 242/5/95 | -2.405 | 1.927 | 10.119 |
| 3456 | FCFS | 342 | 153/106/83 | -1.045 | 1.089 | 0.719 |
| 3456 | SJF | 342 | 179/85/78 | -7.968 | 7.745 | 4.447 |
| 3456 | FCFS + Min-Finish | 342 | 82/120/140 | 3.499 | -3.828 | -2.901 |
| 3456 | SJF + Min-Finish | 342 | 144/100/98 | -7.219 | 7.069 | 2.118 |
| 3456 | Joint Min-Finish | 342 | 145/100/97 | -7.248 | 7.095 | 2.148 |
| 3456 | Random feasible | 342 | 293/3/46 | -29.910 | 23.962 | 22.002 |

### Collectif descriptif des trois seeds, pas une ensemble policy

| Baseline | Aggregate % | Mean case % | Source macro ratio % | Mean source aggregate % |
|---|---|---|---|---|
| FCFS | -11.050 | -13.176 | -13.267 | -8.075 |
| SJF | -3.578 | -7.605 | -4.265 | -2.312 |
| FCFS + Min-Finish | -16.571 | -16.799 | -19.583 | -13.265 |
| SJF + Min-Finish | -4.337 | -10.108 | -4.609 | -3.788 |
| Joint Min-Finish | -4.308 | -10.075 | -4.582 | -3.744 |
| Random feasible | 14.630 | 15.897 | 15.393 | 14.618 |

## 7. Comparaisons par workflow family

| Group | FCFS (s) | SJF (s) | FCFS + Min-Finish (s) | SJF + Min-Finish (s) | Joint Min-Finish (s) | Random feasible (s) | PPO 1234 (s) | PPO 2345 (s) | PPO 3456 (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1000genome | 186.927 | 212.808 | 173.630 | 215.577 | 215.577 | 274.455 | 209.818 | 284.303 | 185.297 |
| epigenomics | 107.852 | 109.853 | 105.119 | 106.771 | 106.849 | 124.228 | 108.806 | 118.544 | 107.342 |
| montage | 30.271 | 30.412 | 29.288 | 29.731 | 29.731 | 35.593 | 31.850 | 28.896 | 29.077 |

Les deux réductions relatives, les SD/IQR, completion rates et macro-averages par groupe et seed figurent dans subgroup_results.csv et paired_subgroup_comparisons.csv. Aucun missing size interpolé.

## 8. Comparaisons par taille réelle

| Group | FCFS (s) | SJF (s) | FCFS + Min-Finish (s) | SJF + Min-Finish (s) | Joint Min-Finish (s) | Random feasible (s) | PPO 1234 (s) | PPO 2345 (s) | PPO 3456 (s) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 61.685 | 69.691 | 56.831 | 66.179 | 66.179 | 98.947 | 69.802 | 94.330 | 61.621 |
| 20 | 107.249 | 117.028 | 100.243 | 117.720 | 117.720 | 147.425 | 116.446 | 148.814 | 106.352 |
| 26 | 235.386 | 264.820 | 224.891 | 274.394 | 274.394 | 329.525 | 261.616 | 325.113 | 235.969 |
| 30 | 70.922 | 71.085 | 69.740 | 69.485 | 69.485 | 79.636 | 70.406 | 76.580 | 70.121 |
| 40 | 87.074 | 87.250 | 83.418 | 86.113 | 86.294 | 92.575 | 86.501 | 91.337 | 84.288 |
| 50 | 94.358 | 96.890 | 93.275 | 93.820 | 93.820 | 100.801 | 97.375 | 96.131 | 92.100 |

Les deux réductions relatives, les SD/IQR, completion rates et macro-averages par groupe et seed figurent dans subgroup_results.csv et paired_subgroup_comparisons.csv. Aucun missing size interpolé.

## 9. Sensibilité à la pression de ressources

| Group | FCFS (s) | SJF (s) | FCFS + Min-Finish (s) | SJF + Min-Finish (s) | Joint Min-Finish (s) | Random feasible (s) | PPO 1234 (s) | PPO 2345 (s) | PPO 3456 (s) |
|---|---|---|---|---|---|---|---|---|---|
| A_generous | 58.278 | 65.073 | 56.959 | 61.105 | 61.105 | 108.365 | 64.287 | 103.699 | 58.502 |
| B_intermediate | 90.456 | 101.896 | 85.304 | 100.823 | 100.823 | 119.273 | 101.148 | 117.381 | 89.588 |
| C_constrained | 139.134 | 141.667 | 131.974 | 144.464 | 144.550 | 146.824 | 141.623 | 146.167 | 136.643 |

Les deux réductions relatives, les SD/IQR, completion rates et macro-averages par groupe et seed figurent dans subgroup_results.csv et paired_subgroup_comparisons.csv. Aucun missing size interpolé.

## 10. Sensibilité au délai d'observation

| Group | FCFS (s) | SJF (s) | FCFS + Min-Finish (s) | SJF + Min-Finish (s) | Joint Min-Finish (s) | Random feasible (s) | PPO 1234 (s) | PPO 2345 (s) | PPO 3456 (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 82.562 | 92.422 | 78.779 | 91.702 | 91.788 | 116.122 | 92.368 | 112.648 | 80.372 |
| 5 | 92.018 | 97.980 | 87.718 | 96.720 | 96.720 | 118.554 | 97.709 | 114.778 | 91.719 |
| 20 | 113.288 | 118.234 | 107.739 | 117.970 | 117.970 | 139.786 | 116.981 | 139.821 | 112.643 |

Les deux réductions relatives, les SD/IQR, completion rates et macro-averages par groupe et seed figurent dans subgroup_results.csv et paired_subgroup_comparisons.csv. Aucun missing size interpolé.

## 11. Utilisation, placement et communication

| Policy | Active CPU % | Active memory % | All-node CPU % | Edge % | Comm s | Payload MB |
|---|---|---|---|---|---|---|
| FCFS | 54.421 | 29.065 | 30.367 | 22.477 | 3.922 | 48.185 |
| SJF | 54.555 | 29.262 | 31.351 | 22.613 | 3.962 | 49.209 |
| FCFS + Min-Finish | 54.328 | 28.910 | 30.586 | 23.979 | 3.693 | 47.472 |
| SJF + Min-Finish | 54.622 | 29.460 | 31.222 | 24.406 | 3.737 | 48.514 |
| Joint Min-Finish | 54.626 | 29.467 | 31.196 | 24.406 | 3.738 | 48.654 |
| Random feasible | 51.378 | 29.336 | 33.624 | 48.568 | 5.557 | 76.419 |
| PPO 1234 | 55.389 | 29.378 | 31.883 | 37.680 | 4.733 | 62.775 |
| PPO 2345 | 54.969 | 30.012 | 33.031 | 28.172 | 3.809 | 45.887 |
| PPO 3456 | 52.353 | 30.804 | 28.855 | 24.588 | 3.905 | 49.802 |

Active utilization : moyenne non pondérée des nodes actifs, resource-time/(capacity×union active intervals), inactive nodes exclus. All-node/native utilization : resource-time/(capacity×makespan) puis moyenne sur tous les nodes, y compris inactifs. Memory native est disponible dans les CSV. Pas une mesure réelle d'un cluster. Communication delay est la somme des delays par dépendance, pas une durée critique soustrayable du makespan ; payload mesure le volume inter-node comptabilisé par le simulateur, pas du network traffic mesuré ni un modèle de congestion. Edge fraction du tableau est une moyenne des fractions par cas (pas le ratio des tâches poolées).

PPO moyen / référence : active CPU 54.237 / 54.328 % ; active memory 30.065 / 28.910 % ; all-node CPU 31.256 / 30.586 %. Edge fraction moyenne par cas 30.147 / 23.979 % ; communication cumulée 4.149 / 3.693 s ; payload transféré 52.821 / 47.472 MB. Une active utilization plus élevée peut refléter concentration et ne prouve pas une meilleure efficacité globale.

## 12. Computational overhead

| Policy | Policy ms/decision | Mean policy ms/case | Mean simulation ms/case | Mean decisions |
|---|---|---|---|---|
| FCFS | 0.0051 | 0.138 | 3.392 | 26.79 |
| SJF | 0.0069 | 0.186 | 3.607 | 26.79 |
| FCFS + Min-Finish | 0.0153 | 0.410 | 4.013 | 26.79 |
| SJF + Min-Finish | 0.0163 | 0.437 | 4.125 | 26.79 |
| Joint Min-Finish | 0.0356 | 0.955 | 4.372 | 26.79 |
| Random feasible | 0.0015 | 0.040 | 3.589 | 26.79 |
| PPO 1234 | 0.8464 | 22.674 | 26.974 | 26.79 |
| PPO 2345 | 0.8507 | 22.791 | 26.939 | 26.79 |
| PPO 3456 | 0.8268 | 22.150 | 26.175 | 26.79 |

PPO : 0.8413 ms par décision (ratio somme temps / somme décisions), contre 0.0153 ms pour la référence, soit 55.01×. Le temps policy inclut feature construction et tensor conversion ; il exclut env.step/reset. L'ordre des policies est fixe, la machine est partagée ; pas de benchmark matériel contrôlé.

Les mesures ne comprennent pas le chargement checkpoint, hashing ni output I/O au niveau simulation. Elles incluent ces coûts dans le temps de campagne selon la frontière documentée. Pas de GPU, pas d'inférence dans un vrai scheduler Kubernetes ; aucune mesure energy/cost.

## 13. Généralisation cross-seed et source-instance

La généralisation n'est pas uniforme entre seeds ; aucune ne bat la référence fixe en moyenne globale. Makespan moyen par seed : 1234: 102.353 s; 2345: 122.416 s; 3456: 94.911 s. Sample SD des trois moyennes : 14.227 s ; moyenne des SD inter-seed par condition : 19.561 s. La variabilité est observée, sans sélectionner la meilleure seed et sans démonstration de convergence.

| Source instance | FCFS mean s | SJF mean s | FCFS + Min-Finish mean s | SJF + Min-Finish mean s | Joint Min-Finish mean s | Random feasible mean s | PPO 1234 mean s | PPO 2345 mean s | PPO 3456 mean s |
|---|---|---|---|---|---|---|---|---|---|
| 1000genome-chameleon-10ch-100k-001.json | 167.071 | 198.519 | 158.613 | 212.522 | 212.522 | 247.367 | 212.653 | 287.850 | 168.432 |
| 1000genome-chameleon-12ch-100k-001.json | 205.779 | 217.037 | 190.938 | 216.637 | 216.637 | 297.272 | 214.792 | 297.087 | 202.462 |
| 1000genome-chameleon-14ch-100k-001.json | 187.931 | 222.868 | 171.340 | 217.574 | 217.574 | 278.724 | 202.010 | 267.972 | 184.998 |
| epigenomics-chameleon-hep-1seq-100k-001.json | 82.057 | 82.475 | 78.378 | 76.933 | 77.205 | 102.941 | 79.480 | 95.366 | 81.061 |
| epigenomics-chameleon-hep-1seq-50k-001.json | 106.666 | 109.803 | 104.243 | 106.481 | 106.481 | 120.213 | 107.855 | 116.923 | 108.747 |
| epigenomics-chameleon-hep-2seq-50k-001.json | 129.675 | 131.804 | 127.387 | 130.931 | 130.931 | 145.273 | 133.218 | 138.708 | 126.963 |
| montage-chameleon-2mass-005d-001.json | 31.099 | 31.231 | 30.238 | 30.532 | 30.532 | 37.538 | 33.078 | 30.296 | 29.046 |
| montage-chameleon-2mass-015d-001.json | 28.591 | 28.604 | 26.948 | 27.775 | 27.775 | 31.595 | 29.243 | 26.354 | 27.920 |
| montage-chameleon-2mass-01d-001.json | 31.123 | 31.400 | 30.679 | 30.887 | 30.887 | 37.647 | 33.228 | 30.039 | 30.264 |

## 14. Résultats défavorables et failures

Face à la référence, 561 comparaisons seed-condition sur 1026 sont défavorables à PPO, 228 égales et 237 favorables. Plus mauvaise réduction agrégée source-instance/seed : 1000genome-chameleon-10ch-100k-001.json / ppo_C_decay_seed_2345 (-81.480 %). Les CSV détaillés conservent aussi les cas défavorables face à chacune des six baselines.

| Source instance | PPO | Aggregate reduction % | B/E/W |
|---|---|---|---|
| 1000genome-chameleon-10ch-100k-001.json | 2345 | -81.480 | 0/0/27 |
| 1000genome-chameleon-14ch-100k-001.json | 2345 | -56.398 | 0/0/27 |
| 1000genome-chameleon-12ch-100k-001.json | 2345 | -55.593 | 2/0/25 |
| 1000genome-chameleon-10ch-100k-001.json | 1234 | -34.071 | 0/6/21 |
| epigenomics-chameleon-hep-1seq-100k-001.json | 2345 | -21.674 | 4/3/29 |
| 1000genome-chameleon-14ch-100k-001.json | 1234 | -17.900 | 0/6/21 |
| 1000genome-chameleon-12ch-100k-001.json | 1234 | -12.493 | 2/12/13 |
| epigenomics-chameleon-hep-1seq-50k-001.json | 2345 | -12.164 | 8/6/31 |
| montage-chameleon-2mass-005d-001.json | 1234 | -9.393 | 14/4/27 |

Outcomes incomplets conservés : 0. Tous les cas et comparaisons négatifs restent disponibles, y compris face à Random feasible. Aucun checkpoint ni configuration n'a été ajusté après lecture des résultats.

## 15. Réponses aux research questions

### RQ1

Non en moyenne face aux cinq heuristiques fixes : la moyenne des trois seeds est moins favorable à chacune ; les trois seeds battent en revanche Random feasible en moyenne. La moyenne descriptive des trois seeds est 106.560 s (macro source-instance 122.076 s). Face à la référence fixée FCFS + Min-Finish (91.412 s), la réduction du ratio des moyennes est -16.571 %, mais la moyenne des réductions par cas est -16.799 %. La baseline au plus faible makespan moyen observé est FCFS + Min-Finish (91.412 s) ; ce constat ne change pas la référence prédéfinie.

### RQ2

Comparaisons PPO moyen / référence fixe par famille : 1000genome: 226.473 / 173.630 s, réduction agrégée -30.434 %; epigenomics: 111.564 / 105.119 s, réduction agrégée -6.132 %; montage: 29.941 / 29.288 s, réduction agrégée -2.228 %. Les familles ne partagent pas nécessairement les mêmes tailles ni les mêmes runtimes ; pas d'effet causal isolé de la famille.

### RQ3

Sensibilité aux capacités : A_generous: PPO 75.496 s, référence 56.959 s, réduction -32.545 %; B_intermediate: PPO 102.706 s, référence 85.304 s, réduction -20.400 %; C_constrained: PPO 141.478 s, référence 131.974 s, réduction -7.201 %. Les workflows et délais sont appariés ; les configurations modifient plusieurs capacités d'infrastructure ensemble.

### RQ4

Sensibilité au délai : 0 s: PPO 95.129 s, référence 78.779 s, réduction -20.753 %; 5 s: PPO 101.402 s, référence 87.718 s, réduction -15.601 %; 20 s: PPO 123.148 s, référence 107.739 s, réduction -14.302 %. Rejected admissions totales : 0. Des observations naturellement pessimistes ne testent pas une disponibilité optimiste ni une partial observability générale. Observation waiting time n'est pas mesuré correctement par le chemin RL : les zéros bruts proviennent d'un compteur non incrémenté. Ce champ est unavailable/null dans l'analyse ; aucun zéro interprété comme absence d'attente.

### RQ5

La généralisation n'est pas uniforme entre seeds ; aucune ne bat la référence fixe en moyenne globale. Makespan moyen par seed : 1234: 102.353 s; 2345: 122.416 s; 3456: 94.911 s. Sample SD des trois moyennes : 14.227 s ; moyenne des SD inter-seed par condition : 19.561 s. La variabilité est observée, sans sélectionner la meilleure seed et sans démonstration de convergence.

### RQ6

PPO moyen / référence : active CPU 54.237 / 54.328 % ; active memory 30.065 / 28.910 % ; all-node CPU 31.256 / 30.586 %. Edge fraction moyenne par cas 30.147 / 23.979 % ; communication cumulée 4.149 / 3.693 s ; payload transféré 52.821 / 47.472 MB. Une active utilization plus élevée peut refléter concentration et ne prouve pas une meilleure efficacité globale.

### RQ7

PPO : 0.8413 ms par décision (ratio somme temps / somme décisions), contre 0.0153 ms pour la référence, soit 55.01×. Le temps policy inclut feature construction et tensor conversion ; il exclut env.step/reset. L'ordre des policies est fixe, la machine est partagée ; pas de benchmark matériel contrôlé.

### RQ8

Face à la référence, 561 comparaisons seed-condition sur 1026 sont défavorables à PPO, 228 égales et 237 favorables. Plus mauvaise réduction agrégée source-instance/seed : 1000genome-chameleon-10ch-100k-001.json / ppo_C_decay_seed_2345 (-81.480 %). Les CSV détaillés conservent aussi les cas défavorables face à chacune des six baselines.

## 16. Threats to validity

- **External validity** : neuf source executions, trois par famille ; subgraphs connectés limités à 10–50 tâches (26 pour trois 1000Genome). Pas les workflows complets, pas toutes les classes de scientific workflows.
- **Construct validity** : recorded task runtimes/file payloads, mais synthetic CPU/memory, fixed infrastructure et modèle de communication sans réseau Kubernetes réel. Les boundary transfers sont exclus.
- **Dependence et weighting** : chevauchement de subgraphs, répétitions delay/config, trois seeds ; pooled et macro source-instance explicitement séparés. Pas d'inférence IID ni de significance extrapolée.
- **Timing validity** : CPU partagé, ordre fixe des policies, pas de warmup/replicates matériels dédiés ; les ratios d'overhead sont descriptifs de cette exécution.
- **Observation validity** : naturellement pessimistic delayed observations ; absence de rejected admissions ne démontre pas robustness à optimistic observations ou external dynamics. Le compteur observation_wait_time n'est pas instrumenté dans le chemin RL ; aucune analyse de la durée d'attente n'est possible.
- **Selection validity** : C_decay et checkpoints sélectionnés sur development uniquement. Le test final est unique et les trois seeds sont publiées ; aucune amélioration post-test.

## 17. Limitations restantes et artifacts

Pas de real Kubernetes deployment validation, pas de proof de convergence, optimalité globale ou catastrophic forgetting. Une différence empirique de makespan ne suffit pas à prouver un mécanisme causal de généralisation. Une random realization par cas ; trois training seeds seulement. Les URLs upstream pointent sur main mais les octets sont pinned par SHA-256. Les plages de tailles diffèrent par famille ; attention aux comparaisons agrégées entre familles.

Artifacts : raw case JSON et CampaignGuard dans le dossier campagne ; policy_results.csv, subgroup_results.csv, paired_cases.csv, paired_comparisons.csv, paired_subgroup_comparisons.csv, cross_seed_analysis.json, research_questions.json, integrity_verification.json, postprocessing_validation.json et dix figures PNG 300 dpi/PDF vectoriels. Le script phase10d_analyze.py permet la reproduction de l'analyse dans un nouveau dossier.

## 18. Conclusions

Non en moyenne face aux cinq heuristiques fixes : la moyenne des trois seeds est moins favorable à chacune ; les trois seeds battent en revanche Random feasible en moyenne. La moyenne descriptive des trois seeds est 106.560 s (macro source-instance 122.076 s). Face à la référence fixée FCFS + Min-Finish (91.412 s), la réduction du ratio des moyennes est -16.571 %, mais la moyenne des réductions par cas est -16.799 %. La baseline au plus faible makespan moyen observé est FCFS + Min-Finish (91.412 s) ; ce constat ne change pas la référence prédéfinie.

Le résultat collectif est défavorable face aux cinq heuristiques et favorable face au random scheduling ; il ne justifie ni la sélection a posteriori d'une seed ni une nouvelle optimisation sur ce held-out. **PASS pour l'exécution scientifique et l'intégrité ; PARTIAL pour la couverture métrique** (observation waiting time unavailable), sous les limitations explicites ci-dessus. Arrêt après Phase 10D, avant Phase 11 et avant rédaction/modification de Chapter 4.
