# Phase 10D - Gate de l'evaluation scientifique finale

## Portee et arret obligatoire

Ce livrable prepare uniquement les Tasks 0-6. Aucune performance held-out
n'est calculee, aucune nouvelle donnee n'est telechargee et aucun training
ou tuning n'est autorise. Le lancement final exige une nouvelle approbation
explicite, le commit du runner et du protocole gele, puis un working tree
propre. Aucun commit ou push automatique.

Les outputs Phase 10C etaient deja staged au debut de cette intervention.
Ils restent intacts; leur statut initial et les SHA-256 de tous les
resultats preexistants sont captures separement du statut de preparation.

## Selection finale figee avant le held-out

Les trois seeds C_decay sont retenus, sans choisir le seed le plus favorable.
Le ranking reste : completion maximale, mean makespan development minimal,
puis earliest checkpoint en cas d'egalite. Le runner recalcule ce ranking
sur les 40 checkpoints de chaque seed, verifie le best annonce, puis
reproduit les 96 cas development de chacun des trois checkpoints.

| Seed | Episode | Development mean makespan (s) | Checkpoint SHA-256 |
|---|---:|---:|---|
| 1234 | 575 | 77.25413886482711 | `3284c4fcc1ee57cae6f90d6874ec2f3a4911f7e65e55c4901b2b700e26f95f19` |
| 2345 | 225 | 73.833657761541 | `8efad13ed355df0da9fb97dcb794334f61b7c7aa00e891fac181f89e43b83855` |
| 3456 | 550 | 72.53731290520649 | `93da7ef1946ee46e8241010aa4902222c7e20bfa23b03b2c210ec64107432f5c` |

`final_model_selection.json` conserve les chemins complets relatifs au
repository, les SHA-256 des fichiers et des tensors, les hyperparameters
effectifs, les hashes de configuration, le commit de training, les preuves
development et l'architecture ActorCritic (shared MLP, hidden_dim=64, ReLU,
actor par candidat, critic mean-pooling). Aucun last-checkpoint sensitivity
analysis n'est inclus.

Les features restent strictement celles du training : candidate_dim=22,
global_dim=4, scales fixes duration=300, payload=50000000, time=600,
divisions structurelles/capacites et clipping selon `rl/features.py`.
Aucune statistique n'est ajustee sur le held-out.

## Audit des datasets, sans scheduling

Le runner relit les fichiers locaux originaux et leurs manifests, sans
modification. Il reutilise l'importer WfCommons et l'extracteur existants
avec ResourceProfile historique, resource seed=7 et extraction seed=1.
Il verifie les SHA-256, tailles, URLs, schema 1.6, identifiants, runtimes,
selected task IDs, provenance complete, dependencies internes, payloads
issus des fichiers partages, acyclicite et faisabilite statique.

Neuf fichiers sources distincts constituent les provenance groups :
trois Montage, trois Epigenomics, trois 1000Genome. Les noms internes
d'execution peuvent se repeter; l'unite de provenance est donc le filename
original et son SHA-256, jamais le seul champ name.

| Etat | Nombre |
|---|---:|
| Entrees historiques demandees | 45 |
| Extractions valides | 44 |
| Omission deja documentee : Epigenomics 41 tasks, target 50 | 1 |
| Aliases exacts retires par canonical fingerprint | 6 |
| Workloads uniques conserves | 38 |
| Paires de tailles avec overlap intra-instance, avant deduplication | 86 |

Les trois sources 1000Genome produisent chacune le meme DAG de 26 tasks
pour targets 30/40/50. Le premier est conserve, les deux aliases sont
documentes et non reevalues. L'utilisateur a explicitement choisi de
conserver les trois DAGs uniques dans un sous-groupe **actual size 26**.
Aucune regeneration, padding ou modification de demands n'est effectuee.

| Actual task count | Workloads uniques |
|---|---:|
| 10 | 9 |
| 20 | 9 |
| 26 | 3 |
| 30 | 6 |
| 40 | 6 |
| 50 | 5 |

La separation est verifiee par fingerprints contre les streams
synthetiques historiques et Phase 10C, la validation Phase 9, la grille
Phase 10 et les 25 Montage development extractions. Les manifests de
training Phase 10C sont compares a leur reconstruction deterministe.
L'audit inspecte uniquement les DAGs et metadata, pas leurs performances.

Limites de provenance : les URLs historiques pointent vers `main`, pas
un upstream commit immutable. Les SHA-256 locaux fixent les bytes verifies;
aucune revalidation reseau n'est effectuee. Des subgraphs du meme original
se recouvrent et ne sont pas des executions independantes.

## Matrice finale proposee et gelee

38 workloads uniques x 3 configurations x 3 delais x 9 policies =
**3078 evaluations primaires**, soit 342 cas workload/configuration/delay
par policy. Montage : 15 workloads; Epigenomics : 14; 1000Genome : 9.

Les configurations sont les fichiers existants, sans modification :

| Label | Fichier |
|---|---|
| A_generous | `configs/edge_cloud_pegasus.json` |
| B_intermediate | `configs/edge_cloud_pegasus_b_intermediate.json` |
| C_constrained | `configs/edge_cloud_pegasus_c_constrained.json` |

Delais : 0, 5, 20 s. Mode : `observed_only_admission`. Toutes les policies
utilisent les memes Task/Dependency/Node/Link immutables et un environnement
fraichement construit par cas. Les 132 paires extraction/configuration
historiques sont statiquement faisables, avant deduplication.

Policies : FCFS, SJF, independent FCFS + Min-Finish, independent SJF +
Min-Finish, joint Min-Finish, random feasible, PPO C_decay seeds
1234/2345/3456. Les cinq adapters heuristiques et l'inference PPO sont
reutilises, jamais redefinis.

PPO est deterministe, network.eval et inference_mode, sans optimizer step.
Les hashes des parameters sont controles avant/apres chaque cas et en fin
de campagne. La policy random utilise, par cas, les 16 premiers hex digits
de SHA-256(`phase10d-v1|fingerprint|configuration|delay(.1f)`).
Une seule replicate random par cas est predefinie.

## Runner, isolation et erreurs

`run_phase10_heldout_evaluation.py` expose trois modes exclusifs :

```powershell
python -B run_phase10_heldout_evaluation.py --prepare-gate
python -B run_phase10_heldout_evaluation.py --smoke-development --protocol <evaluation_protocol.json>
```

Le premier mode gele les models avant l'audit et ecrit un nouveau dossier
exclusif sous `results/phase10_heldout_gate/`. Le deuxieme ne charge aucun
workload held-out : il utilise un synthetic development 10-task et un
Montage development 50-task, avec les neuf policies et toutes les
conditions, soit 162 evaluations development.

**Commande finale documentaire uniquement, interdite a ce gate :**

```powershell
python -B run_phase10_heldout_evaluation.py --execute --protocol <evaluation_protocol.json> --approved-protocol-sha256 <approved_sha256>
```

Le mode final refuse tout arbre initialement dirty, toute divergence de
source/configuration depuis le freeze, un hash d'approbation incorrect ou
un input dataset/model modifie. CampaignGuard surveille l'integrite et
autorise uniquement ses propres outputs explicites. Un dossier unique
sous `results/phase10_heldout/` conserve chaque evaluation et le ledger.

Un echec/truncation du simulateur est un resultat conserve, pas une raison
d'exclure ou relancer un cas. Une exception logicielle inattendue est
enregistree explicitement puis propagee : la campagne s'arrete, sans
success-shaped fallback. Decision budget=5000, advance budget=100000,
identiques pour toutes les policies.

## Definitions des mesures

Chaque cas conserve famille, source originale, workload/fingerprint,
actual/target size, DAG depth, configuration/delai, policy, seed et hash
checkpoint, makespan simule, completed count/rate, terminated/truncated,
failure reason, placements, runtime par task, communication et volume
transfere, decisions, admission attempts/rejections et observation waiting.

`mean_active_cpu_utilization` et `mean_active_memory_utilization` sont les
moyennes non ponderees des taux par node actif : integral resource occupancy
/ (capacity x union des intervalles actifs). Les nodes jamais actifs sont
exclus de cette moyenne, mais les utilisations natives de **tous** les nodes
sont aussi conservees. L'occupation est bornee au temps effectivement
simule pour un cas incomplet; elle n'inclut pas un futur runtime non execute.

Le makespan natif utilise les finish times completes; les compteurs natifs
d'occupation incluent les runtimes reserves. Ces mesures partielles ne
doivent pas faire apparaitre un cas incomplet comme meilleur.

Le policy computation time inclut feature construction, tensor conversion
et inference/heuristique, mais exclut reset/env.step. Le simulation wall
time inclut reset et steps, exclut chargement des models, hashes et I/O.
Ces temps reels ne sont pas le makespan simule. Les couts complets du runner
sont egalement enregistres. Les timings du smoke sont des estimations
d'ordre de grandeur sur une machine partagee, pas des benchmarks hardware.

## Plan statistique predeclare

Chaque seed PPO est compare separement a chaque heuristic fixe sur les
memes fingerprint/configuration/delay. Le reference plot normalise est
**independent_fcfs_min_finish**, fixe avant le held-out.

Rapporter mean, median, sample standard deviation, IQR, completion rate,
better/equal/worse (tolerance absolue 1e-9 s), paired absolute differences,
variabilite inter-seeds et les **deux** mesures distinctes :

1. `100 * (1 - mean(PPO) / mean(Baseline))`.
2. `mean(100 * (1 - PPO_i / Baseline_i))`.

Les ratios a baseline makespan zero sont indefinis : null et compte
explicite, jamais un succes suppose. Les makespans appariees portent sur
les paires toutes deux completes avec denominateurs explicites; tous les
echecs restent dans les taux et tables originales.

Ventilations : famille, source instance, actual DAG size, infrastructure,
observation delay. Fournir pooled case averages et macro-averages a poids
egal entre sources originales. Subgraphs, delais et configurations sont
des mesures repetees, pas des samples independants.

Analyse descriptive par defaut. Pas de test IID sur les 342 cas. Si des
uncertainty intervals sont ensuite demandes, resampling des sources
originales avec tous leurs cas emboites, stratifie par famille; avec trois
sources/famille et trois seeds, ne pas surinterpreter la significativite.

## Questions scientifiques reservees a l'apres-approbation

RQ1-RQ8 (makespan, famille, pression ressources, delai, inter-seed,
utilisation/communication, overhead, conditions defavorables) restent
**sans reponse held-out a ce gate**. Les futures figures PNG/PDF montreront
resultats favorables et defavorables, taille reelle, provenance groupee et
trajectoires/points par seed; aucune valeur fictive.

Ce projet valide une simulation Kubernetes-inspired, pas un deploiement
Kubernetes reel. Training synthetique et traces scientifiques sont
distincts. Les runtimes/payloads viennent des traces, CPU/memory sont
synthetiques. Une observation naturellement pessimiste avec zero rejet
ne demontre pas la robustesse a des observations optimistes arbitraires.
Stabilite empirique development n'est ni convergence prouvee, ni optimalite
globale, ni preuve de catastrophic forgetting.
