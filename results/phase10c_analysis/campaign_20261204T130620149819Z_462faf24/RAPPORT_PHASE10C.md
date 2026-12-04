# Phase 10C - Rapport de campagne controlee

**PASS execution et integrite** : neuf runs termines; aucun run relance,
aucun resultat defavorable exclu. La reussite technique ne signifie pas
que les interventions satisfont les criteres scientifiques.

Commit source : `d70564fe29b377cba8c9628d2df93b1762267362`.
Campagne : `results\phase10_ablations\campaign_20261204T130620149819Z_462faf24`.

## Commandes effectivement executees

```powershell
python -B run_phase10_ablations.py --experiments A_control B_mixed C_decay --seeds 1234 2345 3456 --max-episodes 1000 --eval-frequency 25 --require-clean
python -B analyze_phase10_ablations.py --runs results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\A_control\seed_1234_20261204T130624314229Z_d4cbb2ce results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\A_control\seed_2345_20261204T131313774935Z_e2ec8cf8 results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\A_control\seed_3456_20261204T133146552421Z_da1dafcf results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\B_mixed\seed_1234_20261204T133824208564Z_68bbc3ff results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\B_mixed\seed_2345_20261204T140316738779Z_b6164f82 results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\B_mixed\seed_3456_20261204T140921892715Z_b7b32687 results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\C_decay\seed_1234_20261204T141620037286Z_2c8005ec results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\C_decay\seed_2345_20261204T142401933058Z_7ef4cb39 results\phase10_ablations\campaign_20261204T130620149819Z_462faf24\C_decay\seed_3456_20261204T143157086447Z_51733ba9 --output results\phase10c_analysis\campaign_20261204T130620149819Z_462faf24\scientific_comparison.json
```

La verification et les figures sont reproductibles avec le script
`phase10c_report.py` fourni dans ce dossier. Il exige un nouveau
repertoire de sortie, refuse tout ecrasement et ne lit aucun held-out.

## Integrite et volumes

- Statut Git pre-campagne : chaine vide; working tree propre.
- Commit et hashes source/configuration inchanges dans les neuf runs.
- 227 fichiers historiques verifies par SHA-256.
- 82 hashes de fichiers produits verifies; hash actuel du state conserve separement.
- Le state contient le ledger avant sa propre reecriture, pas un autohash impossible.
- Les statuts Git bruts pre/post sont dans `integrity_verification.json`.
- Le statut post-campagne inclut legitimement les outputs non suivis.
- 32 workflows development uniques, 96 cas fixes, 40 checkpoints par run.
- Aucun fingerprint training partage avec la grille development dans les neuf manifestes.
- Aucun acces aux neuf instances scientifiques held-out; pas de Phase 10D.
- Episodes : 9000; transitions : 209483.
- Terminated training : 9000; truncated : 0; incomplete : 0.
- Evaluations de cas validation : 34560; truncated : 0; incomplete : 0.
- Losses, diagnostics et tensors des 18 checkpoints best/last finis.
- Les 18 checkpoints best/last reproduisent exactement leurs 96 cas
  development en evaluation deterministe (1728 cas verifies).

## Resultats des neuf agents

Strongest heuristic : `independent_fcfs_min_finish`, mean makespan 74.284938 s.
Best et final utilisent le completion-first ranking. Sustained est la
mediane des neuf moyennes de validation aux episodes 800,825,...,1000.
Les colonnes H% et A% sont des ratios de moyennes agregees, avec
amelioration positive. Les moyennes des ratios par workload sont
presentees dans une table distincte : elles ne sont pas interchangeables.

| Arm | Seed | Best episode | Best s | Final s | Sustained s | Degradation % | H % | A % | Transitions | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_control | 1234 | 100 | 71.269807 | 106.149727 | 83.327373 | 48.941 | -42.895 | 0.000 | 24736 | 402.188 |
| A_control | 2345 | 350 | 77.365217 | 105.606263 | 105.789820 | 36.504 | -42.164 | 0.000 | 24351 | 1101.916 |
| A_control | 3456 | 75 | 71.501377 | 86.360035 | 83.950428 | 20.781 | -16.255 | 0.000 | 24857 | 389.776 |
| B_mixed | 1234 | 575 | 70.743075 | 72.469376 | 72.493149 | 2.440 | 2.444 | 31.729 | 20626 | 1484.002 |
| B_mixed | 2345 | 675 | 72.686125 | 104.621292 | 78.821122 | 43.936 | -40.838 | 0.933 | 20164 | 356.314 |
| B_mixed | 3456 | 75 | 71.501377 | 103.849618 | 105.260251 | 45.241 | -39.799 | -20.252 | 20805 | 407.050 |
| C_decay | 1234 | 575 | 77.254139 | 77.661615 | 77.961406 | 0.527 | -4.546 | 26.838 | 24736 | 454.407 |
| C_decay | 2345 | 225 | 73.833658 | 77.893769 | 77.893769 | 5.499 | -4.858 | 26.241 | 24351 | 467.915 |
| C_decay | 3456 | 550 | 72.537313 | 74.060980 | 76.775323 | 2.101 | 0.301 | 14.242 | 24857 | 461.926 |

| Arm | Seed | H ratio of means % | H mean workload relative % | A ratio of means % | A mean workload relative % |
|---|---:|---:|---:|---:|---:|
| A_control | 1234 | -42.895 | -48.785 | 0.000 | 0.000 |
| A_control | 2345 | -42.164 | -46.650 | 0.000 | 0.000 |
| A_control | 3456 | -16.255 | -16.795 | 0.000 | 0.000 |
| B_mixed | 1234 | 2.444 | 1.202 | 31.729 | 28.581 |
| B_mixed | 2345 | -40.838 | -45.518 | 0.933 | 0.782 |
| B_mixed | 3456 | -39.799 | -43.060 | -20.252 | -23.141 |
| C_decay | 1234 | -4.546 | -3.857 | 26.838 | 24.600 |
| C_decay | 2345 | -4.858 | -3.667 | 26.241 | 24.565 |
| C_decay | 3456 | 0.301 | -0.293 | 14.242 | 11.812 |

## Diagnostics PPO enregistres

Moyennes arithmetiques par update; les maximums grad_norm sont avant
gradient clipping. Les moyennes ponderees par transitions ainsi que
les minima, maxima et dernieres valeurs figurent dans `diagnostic_summary.json`.
Les 9000 lignes brutes, sans smoothing, figurent dans `per_episode_diagnostics.csv`.

| Arm | Seed | Approx KL mean | Clip fraction mean | Entropy mean | Grad norm mean | Grad norm max |
|---|---:|---:|---:|---:|---:|---:|
| A_control | 1234 | 0.00063821 | 0.004039 | 1.290772 | 581.205 | 12788.183 |
| A_control | 2345 | 0.00031664 | 0.000847 | 1.290390 | 627.164 | 7652.374 |
| A_control | 3456 | 0.00135347 | 0.012102 | 1.288236 | 560.487 | 8190.414 |
| B_mixed | 1234 | 0.00033007 | 0.001349 | 1.298748 | 562.772 | 7591.463 |
| B_mixed | 2345 | 0.00019384 | 0.000372 | 1.292477 | 629.375 | 9100.450 |
| B_mixed | 3456 | 0.00101758 | 0.007722 | 1.252651 | 659.217 | 19390.078 |
| C_decay | 1234 | 0.00010563 | 0.000044 | 1.298403 | 764.182 | 25784.142 |
| C_decay | 2345 | 0.00003344 | 0.000021 | 1.294607 | 749.592 | 15139.776 |
| C_decay | 3456 | 0.00005709 | 0.000026 | 1.307953 | 726.811 | 21921.850 |

## Variabilite inter-seeds

Sample standard deviation, ddof=1, sur trois seeds independants.
Tous les autres indicateurs, notamment diagnostics et cout, ont leurs
moyenne, sample SD et bornes dans `cross_seed_all_metrics.json`.

| Arm | Metric | Mean s | Sample SD s | Min s | Max s |
|---|---|---:|---:|---:|---:|
| A_control | best_mean_makespan | 73.378800 | 3.454279 | 71.269807 | 77.365217 |
| A_control | final_mean_makespan | 99.372008 | 11.271975 | 86.360035 | 106.149727 |
| A_control | median_final_nine_mean_makespan | 91.022540 | 12.792633 | 83.327373 | 105.789820 |
| A_control | best_to_final_degradation_seconds | 25.993208 | 10.198153 | 14.858657 | 34.879920 |
| B_mixed | best_mean_makespan | 71.643526 | 0.979293 | 70.743075 | 72.686125 |
| B_mixed | final_mean_makespan | 93.646762 | 18.344213 | 72.469376 | 104.621292 |
| B_mixed | median_final_nine_mean_makespan | 85.524841 | 17.381761 | 72.493149 | 105.260251 |
| B_mixed | best_to_final_degradation_seconds | 22.003236 | 17.561556 | 1.726301 | 32.348241 |
| C_decay | best_mean_makespan | 74.541703 | 2.436823 | 72.537313 | 77.254139 |
| C_decay | final_mean_makespan | 76.538788 | 2.148982 | 74.060980 | 77.893769 |
| C_decay | median_final_nine_mean_makespan | 77.543500 | 0.666119 | 76.775323 | 77.961406 |
| C_decay | best_to_final_degradation_seconds | 1.997085 | 1.871772 | 0.407476 | 4.060112 |

## Criteres predeclares et recommandation

Screening : completion integrale, final meilleur que A dans au moins
deux seeds sur trois et amelioration moyenne appariee d'au moins 5%.
Sustained : mediane finale meilleure dans au moins deux seeds sur
trois et aucune deterioration de completion. Aucun seuil modifie.

| Arm | Mean paired improvement vs A % | Screening | Sustained |
|---|---:|---|---|
| B_mixed | 4.136613 | False | True |
| C_decay | 22.440203 | True | True |

Recommandation development : **C_decay**, admissible aux deux
criteres predeclares. Si plusieurs interventions sont admissibles,
cette recommandation privilegie la plus faible moyenne inter-seeds
des medianes sustained; ce departage est descriptif, non un nouveau
test confirmatoire ni un changement des criteres de screening.
Conserver le checkpoint-selection rule approuve : completion
maximale, puis minimum de mean makespan sur le development fixe,
puis premier checkpoint en cas d'egalite. Le jugement de protocole
reste conditionne a la performance sustained, pas au meilleur point isole.

## Figures

PNG 300 dpi et PDF vectoriel dans `figures/`; titres et axes en anglais.
Trajectoires individuelles et moyennes brutes, sans smoothing. Les bandes
representent la sample SD entre seeds, pas un confidence interval.
Les barres best/final/sustained montrent les trois seeds et mean +/- SD.
Les figures size/delay donnent resultats finaux et comparaisons appariees;
les lignes fines representent les seeds, les lignes epaisses les moyennes.

- `01_fixed_validation_learning_curves.png`
- `02_best_final_sustained.png`
- `03_best_to_final_degradation.png`
- `04_learning_rate.png`
- `05_kl_and_clip_fraction.png`
- `06_paired_vs_strongest_heuristic.png`
- `07_performance_by_size.png`
- `08_performance_by_delay.png`
- `09_cross_seed_variability.png`
- `10_entropy_and_gradient_norm.png`

## Cout et limitations

- Temps wall-clock de campagne : 5603.055 s (1.556 h), du metadata initial au dernier state.
- Somme des temps internes des runs : 5525.494 s; exclut certains couts Git/manifestes entre runs.
- Budget reel compare en episodes et transitions, pas uniquement en updates.
- Trois seeds seulement : evidence descriptive; pas de superiorite statistique confirmee.
- Un seul resource configuration; grille development reutilisee pour model selection.
- Les 96 cas sont 32 DAGs repetes a trois delais, pas 96 DAGs independants.
- Training synthetique; Montage development ne prouve pas une generalisation held-out.
- Les gradients rapportes sont les diagnostics moyens stockes, pas chaque tensor gradient.
- Aucune convergence, catastrophic forgetting ou cause de degradation demontree ici.
- Aucun D_combined, GCN, MCTS, nouveau sweep, commit ou push automatique.
- Arret avant Phase 10D; toute evaluation held-out exige une nouvelle approbation.
