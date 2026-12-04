# Phase 10D - Rapport du premier gate (Tasks 0-6 uniquement)

**PASS pour la preparation et la validation fonctionnelle.**
**STOP avant toute evaluation de performance held-out.**

Zero training, tuning, performance held-out ou changement de checkpoint
apres observation de resultats held-out. Aucune conclusion RQ1-RQ8 n'est
encore disponible. Aucun commit/push automatique.

## 1. Models selectionnes et figes

Les trois C_decay best-validation checkpoints ont ete figes ensemble dans
`results/phase10_heldout_gate/20261204T153948128246Z_d7ea140a/final_model_selection.json`.

Le runner recalcule le classement sur les 40 validations development de
chaque seed : completion maximale, mean makespan minimal, earliest tie.
Les 96 cas de chaque checkpoint sont ensuite reproduits exactement, sans
modification des poids : **288/288 cas development identiques**.

| Seed | Episode | Development makespan (s) | Checkpoint SHA-256 |
|---|---:|---:|---|
| 1234 | 575 | 77.25413886482711 | `3284c4fcc1ee57cae6f90d6874ec2f3a4911f7e65e55c4901b2b700e26f95f19` |
| 2345 | 225 | 73.833657761541 | `8efad13ed355df0da9fb97dcb794334f61b7c7aa00e891fac181f89e43b83855` |
| 3456 | 550 | 72.53731290520649 | `93da7ef1946ee46e8241010aa4902222c7e20bfa23b03b2c210ec64107432f5c` |

Chemins sous la campagne Phase 10C :

```text
C_decay/seed_1234_20261204T141620037286Z_2c8005ec/best.pt
C_decay/seed_2345_20261204T142401933058Z_7ef4cb39/best.pt
C_decay/seed_3456_20261204T143157086447Z_51733ba9/best.pt
```

Le manifeste contient architecture, configuration effective, feature
normalization, hashes source/configuration du training, hashes des
checkpoint files et tensors, et preuves de selection development.
Training commit : `d70564fe29b377cba8c9628d2df93b1762267362`.
Aucun last-checkpoint sensitivity analysis n'est ajoute.

## 2. Dataset audit et matrice

Tous les originaux locaux et manifests sont preserves. Audit sans
scheduling : import WfCommons 1.6, hash/URL/source identity, reconstruction
des extractions, DAG et dependencies, recorded task runtimes et shared-file
payloads, ResourceProfile synthetique seed 7 et extraction seed 1.

- Neuf sources : trois Montage, trois Epigenomics, trois 1000Genome.
- 45 entrees demandees; 44 extractions valides.
- Une omission historique : Epigenomics 1seq-100k, target 50, source de 41 tasks.
- Six aliases retires par canonical fingerprint; **38 workloads uniques**.
- 86 overlaps intra-instance reproduits avant deduplication.
- Zero fingerprint partage avec les 4877 fingerprints training/development
  uniques verifies, couvrant les streams et manifests historiques pertinents.
- Toutes les 132 paires extraction/configuration sont statiquement faisables
  avant deduplication, soit 114 paires uniques apres deduplication.

| Actual tasks | Workloads uniques |
|---|---:|
| 10 | 9 |
| 20 | 9 |
| 26 | 3 |
| 30 | 6 |
| 40 | 6 |
| 50 | 5 |

L'utilisateur a choisi l'option A avant toute performance held-out :
conserver les trois DAGs uniques de taille reelle 26 dans un groupe
distinct. Les targets 30/40/50 correspondants ne sont pas interpretes comme
trois workloads differents et la taille reelle n'est jamais masquee.

Matrice gelee : **38 x 3 infrastructures x 3 delais x 9 policies = 3078**
evaluations, soit **342 conditions identiques par policy**.

Infrastructures existantes A_generous/B_intermediate/C_constrained;
delais 0/5/20 s; observed_only_admission. Policies : les cinq heuristiques
existantes, random feasible et les trois PPO selectionnes. Le seed random
par cas est derive de SHA-256 suivant la regle figee dans le protocole.
Aucun workload difficile ne sera exclu apres observation de son resultat.

Les 38 subgraphs ne sont pas des executions independantes. Les neuf
fichenames sources avec SHA-256 constituent les provenance groups.
Certains noms internes d'execution se repetent. Les URLs historiques
pointent sur main; les bytes locaux sont fixes par SHA-256, sans download.

## 3. Runner implemente

Nouveaux fichiers source/documentation :

| Fichier | Role |
|---|---|
| `run_phase10_heldout_evaluation.py` | Modes explicites prepare/smoke/execute, metrics completes, inference immuable, provenance et outputs isoles |
| `rl/heldout_protocol.py` | Freeze des models et audit/reconstruction sans scheduling |
| `tests/test_phase10_heldout.py` | 23 regressions nouvelles |
| `descriptionFiles/PHASE10D_FINAL_EVALUATION_PROTOCOL.md` | Methodologie et plan statistique predeclares |

Aucun fichier source historique, algorithme, hyperparameter, dataset,
manifest historique ou resultat preexistant n'a ete modifie.

Le runner reutilise simulateur, environnement, candidates observed-only,
baseline adapters, features et PPO.load existants. Network eval et
inference_mode, aucun optimizer step, hashes de parameters avant/apres
chaque cas. Toutes les mesures demandees sont presentes, avec placements,
native et active resource utilizations, communication, admissions,
waiting et temps CPU/wall mesures.

Les active utilizations sont definies explicitement dans le protocole.
Le wall-clock computation time n'est pas le workflow makespan simule.
Un resultat incomplete/truncated est conserve; une exception logicielle
est enregistree explicitement puis propagee.

## 4. Tests effectivement executes

```powershell
python -B -m unittest discover -s tests
```

```text
Ran 191 tests in 79.403s

OK
Exit code: 0
```

168 regressions historiques preservees, 23 nouvelles : selection, identity,
determinisme, absence d'optimizer updates, protection des parameters,
fairness, collecte des metrics, active intervals, preservation des
truncations, source/configuration drift, hash drift, explicit approval,
clean-tree rejection, isolation et absence de reconstruction held-out dans
le smoke. Les tests CampaignGuard historiques continuent a verifier
initial clean/dirty, outputs attendus/inattendus et modifications interdites.

Warning historique non bloquant : tensor-to-scalar dans
`test_ppo_agent.py:122`.

Pendant le developpement, les tests ont detecte puis permis de corriger un
acces incorrect aux finish times des tasks encore en cours dans le nouveau
collecteur de metrics. La correction utilise la trace scheduled et borne
l'occupation au temps effectivement simule. Ces corrections ont ete
validees sur fixtures synthetiques, jamais sur une performance held-out.
Des fixtures de tests ont aussi ete completees apres ajout des controles
de provenance. Le resultat ci-dessus est celui de la suite finale.

## 5. Smoke development-only mesure

```powershell
python -B run_phase10_heldout_evaluation.py --smoke-development --protocol results\phase10_heldout_gate\20261204T153948128246Z_d7ea140a\evaluation_protocol.json
```

Exit code 0; **162/162 completes, zero failure, zero truncation**.
Un synthetic development 10-task et un Montage development 50-task,
trois configurations, trois delais, neuf policies.

Les 18 conditions ont chacune les neuf policies, les memes fingerprints
et resource conditions; les trois PPO conservent exactement leurs hashes.
Le smoke ne lit ni ne reconstruit les workloads held-out.

| Mesure | Secondes |
|---|---:|
| Total boucle runner, controles et I/O inclus | 12.485327 |
| Simulation wall-clock cumulee | 2.297702 |
| Policy computations cumules | 1.577159 |

Temps de selection moyen mesure, features et tensor conversion inclus :
PPO 0.882-0.987 ms/decision selon seed; heuristiques fixes
0.007-0.046 ms/decision. Ces mesures development ne prejugent pas de RQ7
sur les workloads scientifiques.

Budget estime : extrapolation lineaire du total smoke **237.22 s**
(environ quatre minutes), dont 43.66 s de simulation par simple scaling.
Prevoir **5-15 minutes** pour la campagne finale, sous reserve du nombre
d'evenements des DAGs scientifiques, du ledger/hashing non lineaire,
du disque et de la charge de la machine partagee. Ce n'est pas une
mesure de performance held-out.

## 6. Reproductibilite et artifacts

Preparation executee :

```powershell
python -B run_phase10_heldout_evaluation.py --prepare-gate --initial-state C:\Users\myahyaoui\.copilot\session-state\6cfe351d-14da-473d-8aa4-c93e649208ac\files\phase10d_initial_state.json
```

| Repertoire | Contenu |
|---|---|
| `results/phase10_heldout_gate/20261204T153948128246Z_d7ea140a/` | Models selection, protocol gele, matrix, dataset audit, provenance, reproduction development |
| `results/phase10_heldout_smoke/20261204T154136572319Z_a4b684d6/` | 162 resultats development, metadata, summary et CampaignGuard state |
| `results/phase10_heldout_gate_review/20261204T153948128246Z_d7ea140a/` | Rapport du gate, test results, verification independante des outputs et estimation de cout |

`evaluation_protocol.json` SHA-256 :

```text
c0a145c0ef3f6c2e8372f64b271de997cf72d9e3a028d4e379cb82d3f1833a6c
```

Le manifeste exact est `heldout_evaluation_manifest.json`. Les source-code
et configuration hashes du freeze sont inclus dans le protocole; les
dataset, acquisition/extraction manifest et training-evidence hashes sont
references dans `dataset_audit.json` et le manifeste.

Au debut de la demande HEAD etait d70564fe et les outputs Phase 10C
etaient staged. Un commit Phase 10C externe est apparu pendant la
preparation : **d3d918b81b724cace6ce16bba8c8d9b04764abba**. Verification :
aucun changement de source/configuration et aucun resultat historique
modifie/supprime par ce commit. Les snapshots conservent cette distinction,
sans pretendre que le working tree du gate etait clean.

**344 fichiers de resultats preexistants** verifies intacts par SHA-256.
Les deux ledgers gate/smoke ont respectivement 7 et 165 hashes verifies,
hors state lui-meme (son hash courant est conserve separement).
Les artifacts de review sont post-gate et scelles dans un delivery
manifest distinct; ils ne sont pas ajoutes retroactivement aux ledgers.

## 7. Protocole d'analyse finale et limites

Analyse appariee par fingerprint/configuration/delay pour chaque PPO seed
contre chaque heuristic fixe; reference normalisee predefinie :
independent_fcfs_min_finish. Rapport mean/median/sample SD/IQR, completion,
better/equal/worse, differences absolues et **deux** reductions relatives
distinctes : ratio de moyennes et moyenne des ratios par cas.

Ventilation famille/source/actual size/infrastructure/delai; macro-average
entre sources en plus du pooling des cas. Ni les overlapping subgraphs,
ni les conditions repetees, ni les PPO seeds ne creent de nouvelles
executions scientifiques independantes. Analyse descriptive par defaut.
Toute uncertainty interval eventuelle doit resampler les sources
originales avec leurs cas emboites, pas les lignes individuellement.

Trois sources/famille et trois seeds limitent fortement l'inference.
Runtimes et payloads sont issus de traces; CPU/memory sont synthetiques.
Boundary inputs supposes disponibles a time zero. Evaluation de simulation
Kubernetes-inspired, pas de validation sur Kubernetes reel. Zero rejet
sous observations naturellement pessimistes ne prouve pas une robustesse
a des observations optimistes arbitraires. Ni convergence, optimalite
globale, catastrophic forgetting, ni generalisation favorable supposee.

## 8. Decision attendue

Le code, le protocole et les preuves de validation sont prets a etre
revus puis commites explicitement par l'utilisateur. Le working tree
reste dirty avec ces nouveaux livrables; le runner final le refusera.

**Commande NON EXECUTEE, reservee a l'apres-approbation et commit :**

```powershell
python -B run_phase10_heldout_evaluation.py --execute --protocol results\phase10_heldout_gate\20261204T153948128246Z_d7ea140a\evaluation_protocol.json --approved-protocol-sha256 c0a145c0ef3f6c2e8372f64b271de997cf72d9e3a028d4e379cb82d3f1833a6c
```

**STOP. Aucune Task 7-11 executee; aucune performance held-out obtenue.**
