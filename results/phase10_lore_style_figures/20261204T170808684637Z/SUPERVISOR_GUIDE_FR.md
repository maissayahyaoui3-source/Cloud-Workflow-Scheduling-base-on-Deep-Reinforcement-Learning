# Phase 10E — Lore-inspired visualization: supervisor guide

## Audit de la source Lore

Référence vérifiée : Haosong Peng, Chuge Wu, Yufeng Zhan et Yuanqing Xia, *Lore: a learning-based approach for workflow scheduling in clouds*, RACS 2022, pp. 47–52, DOI https://doi.org/10.1145/3538641.3561487.

**PDF original fourni par l'utilisateur et inspecté** : `descriptionFiles\Haosong Peng-Lore.pdf`, six pages. Section 4.1 et Table 1 p. 50 ; Figures 5–7 et Section 4.2/4.3 p. 51 ; Figure 8 p. 52. Le texte et les images des figures ont été examinés ; seules des descriptions méthodologiques sont utilisées, aucune valeur ni image de Lore n'est réutilisée comme résultat du projet. Le qualificatif Lore-inspired concerne la présentation et l'interprétation, pas l'identité des protocoles ni une comparaison numérique inter-articles. Le PDF fourni est hashé parmi les inputs.

Sources bibliographiques consultées :

- https://api.crossref.org/works?query.bibliographic=Lore%20Haosong%20Peng%202022&rows=3
- https://api.openalex.org/works/https://doi.org/10.1145/3538641.3561487
- https://api.semanticscholar.org/graph/v1/paper/DOI:10.1145/3538641.3561487?fields=title,openAccessPdf,url

## Correspondance vérifiée avec Section 4 de Lore

| Lore inspecté | Mesure / axes | Raw data requis | Adaptation produite | Différences de protocole |
|---|---|---|---|---|
| Figure 5, p.51 | Distributions makespan : cinq panels N=10/20/30/40/50 ; X=méthodes et positions/indices des points dans chaque région, Y=makespan(s). Boxplots, points, ligne rouge de moyenne | Makespans de 1000 DAGs par taille ; chaque point de Lore moyenne 10 mêmes workflows | 01 : quatre figures fixed/pooled, compact/all9 ; six tailles réelles incluant 26, points individuels et diamant de moyenne | Nos effectifs 9/9/3/6/6/5 par taille ne sont pas artificiellement multipliés ni regroupés par dix ; neuf sources scientifiques, pas 1000 DAGs synthétiques par taille |
| Figure 6, p.51 | Aires CPU et memory : X=Time(s), Y=usage(%), PPO vs Lore sur le même N=30 ; lignes de moyennes | Série temporelle d'occupation de chaque ressource et makespan | 03 : step curves exactes cluster et Edge/Cloud, trois représentants et six policies | Running-only et capacity-weighted explicites ; modèles task-node PPO figés, pas Lore/GCN/MCTS ; courbes événementielles plutôt qu'interpolation visuelle |
| Figure 7, p.51 | Aires CPU/memory de Random : X=Time(s), Y=usage(%), moyennes horizontales ; même exemple N=30 dans le contexte de 4.2 | Intervalles Random et condition identique | 04 : Random sur exactement les mêmes représentants, C/delay5, original per-case seed | Une réalisation random par condition ; pas d'hypothèse imposée de moindre utilisation |
| Figure 8, p.52 | Deux régions MCTS avec/sans guide DRL ; X=DAG Index, Y=Makespan(s), cercles indexés, boxplots et moyennes ; 100 workflows identiques et budget MCTS identique | Makespans appariés par workflow avec/sans composant | 05 : trois interventions A/B/C, final apparié par seed, différences par fingerprint, dégradation et sustained ; 06 : learning curves | Curriculum/LR ablations development-only ; pas d'ablation MCTS ni nouvelle architecture |
| Table 1, p.50 | Lignes=tailles 10/20/30/40/50 ; colonnes=Lore/AC/PPO/Tetris/SJF/Random ; normalized makespans, Random=1 | Makespans appariés policy/Random | 02 : Random reference et FCFS+MF, six tailles réelles, trois seeds et moyenne descriptive | Le texte dit average normalized makespan mais ne précise pas sans ambiguïté ratio des moyennes ou moyenne des ratios : nous publions les deux séparément |

### Protocole Lore versus notre protocole

Lore génère les DAGs synthétiques avec nombre de tâches, longueur, max out-degree, shape et regularity (Section 3.1), et attribue aléatoirement runtimes et demandes CPU/memory (3.2). Section 4.1 utilise 1000 DAGs par taille et regroupe dix workflows par point. Ses comparateurs sont Lore, AC, PPO, Tetris, SJF et Random. Le modèle expose des ressources de cluster agrégées (2.1) et des choix de tâches ; notre action est directement task-node, sur nodes Edge/Cloud de vitesses et capacités différentes, avec communication explicite et observations retardées. Notre held-out utilise recorded runtimes/file payloads mais synthetic CPU/memory, trois frozen training seeds et neuf source executions. Nous ne transférons ni les classements ni les conclusions favorables de Lore. L'article illustre des aires et moyennes d'utilisation ; il ne spécifie pas assez précisément dans 4.2 le calcul de la pondération temporelle pour supposer une équivalence avec notre intégration exacte. La forme publiée de ses courbes n'autorise pas à inventer des mesures intermédiaires dans nos traces.

## Disponibilité des données et limites sémantiques

Les 3 078 cases held-out restent inchangés. Tous sont complets. Les courbes reposent sur task_start_times, task_finish_times, placements, demandes récupérées des manifests figés et capacités de C_constrained. Les fingerprints, runtimes/speed et intégrales resource-time sont vérifiés. Aucun env.reset(), sim.run(), entraînement ou checkpoint inference n'est exécuté par ce script.

Les instants d'admission/réservation ne sont pas sauvegardés ; les courbes de **reserved utilization** sont indisponibles. Le début d'exécution n'est pas assimilé à l'instant de réservation. Les active curves sont suffisantes sans diagnostic replay. Un éventuel protocole optionnel de 18 replays figés est décrit dans trace_availability_audit.json, mais n'a pas été lancé.

`observation_wait_time` reste unavailable : les zéros bruts du chemin RL ne sont pas des mesures d'absence d'attente. Ils ne sont jamais tracés ni interprétés ici.

## Conditions et pondération

Comparaison fixed : **C_constrained, delay 5 s**, tous les fingerprints disponibles pour chaque taille. Comparaison pooled : A/B/C × 0/5/20 s ; une observation par condition réelle et par méthode. Effectifs fixed par taille : 9/9/3/6/6/5 ; pooled : 81/81/27/54/54/45. Ces points ne sont pas des scientific executions indépendantes. Les subgraphs se recouvrent ; neuf sources principales et seulement trois par famille.

PPO mean = (M_1234,i + M_2345,i + M_3456,i)/3 dans chaque condition i, **descriptive cross-seed average, not ensemble policy**. Les figures supplémentaires exposent les trois seeds.

Normalisation 1 : R_ratio = mean(M_policy)/mean(M_reference). Normalisation 2 : R_case = mean(M_policy,i/M_reference,i). Lower is better. Les méthodes utilisent les mêmes clés (fingerprint, infrastructure, delay). Le ratio des moyennes n'est pas la moyenne des ratios. Chaque CSV/LaTeX identifie son estimateur.

Utilisation active : U_resource(t)=100×sum(demand des tâches running)/sum(capacités), avec intervalles [start,finish), idle nodes inclus. Moyenne temporelle = intégrale U(t)dt / makespan propre à chaque policy. Ce n'est pas la moyenne non pondérée des active nodes utilisée par une autre métrique Phase 10D. Pas de prolongement d'une policy après son makespan.

Sélection représentative : N=30 Montage et Epigenomics, N=26 1000Genome ; plus proche profondeur médiane de la famille/taille, puis workload_id lexicographique. Règle sans makespan PPO ; publiée dans plotting_configuration.json et selected_workflows.json.

## Résultat global à préserver

PPO collectif : **106.560 s**, FCFS + Min-Finish : **91.412 s**. Aggregate reduction −16.571 %, mean case reduction −16.799 %. Les trois PPO battent Random en moyenne mais aucune seed ne bat la référence fixe en moyenne globale. C_decay final development 76.539 s reste au-dessus de la meilleure heuristic 74.285 s. B_mixed échoue au screening approuvé. Aucun résultat négatif caché.

## Guide français par figure

### 01_distribution_fixed_C_delay5_compact

**1. Représentation :** Distributions de makespan par taille réelle ; boxplots, médianes, moyennes et points réels.

**2. Calcul :** Boxplots et points calculés directement sur les mêmes fingerprints/configurations/délais ; moyenne PPO par condition seulement.

**3. Résultat observé :** Sur les conditions de cette figure, réduction agrégée du PPO cross-seed mean face à FCFS + MF : -6.606 %. Les distributions exposent aussi les cas défavorables, sans pooling de seeds en faux échantillons indépendants.

**4. Pourquoi ? Hypothèse, non preuve :** Les différences de priorisation et placement peuvent expliquer les écarts ; ce mécanisme n'est pas isolé causalement.

**5. Limites :** N réduit par taille ; chevauchement de subgraphs et répétitions non indépendantes ; tailles 26 uniquement 1000Genome.

### 01_distribution_fixed_C_delay5_all9

**1. Représentation :** Distributions de makespan par taille réelle ; boxplots, médianes, moyennes et points réels.

**2. Calcul :** Boxplots et points calculés directement sur les mêmes fingerprints/configurations/délais ; moyenne PPO par condition seulement.

**3. Résultat observé :** Sur les conditions de cette figure, réduction agrégée du PPO cross-seed mean face à FCFS + MF : -6.606 %. Les distributions exposent aussi les cas défavorables, sans pooling de seeds en faux échantillons indépendants.

**4. Pourquoi ? Hypothèse, non preuve :** Les différences de priorisation et placement peuvent expliquer les écarts ; ce mécanisme n'est pas isolé causalement.

**5. Limites :** N réduit par taille ; chevauchement de subgraphs et répétitions non indépendantes ; tailles 26 uniquement 1000Genome.

### 01_distribution_pooled_compact

**1. Représentation :** Distributions de makespan par taille réelle ; boxplots, médianes, moyennes et points réels.

**2. Calcul :** Boxplots et points calculés directement sur les mêmes fingerprints/configurations/délais ; moyenne PPO par condition seulement.

**3. Résultat observé :** Sur les conditions de cette figure, réduction agrégée du PPO cross-seed mean face à FCFS + MF : -16.571 %. Les distributions exposent aussi les cas défavorables, sans pooling de seeds en faux échantillons indépendants.

**4. Pourquoi ? Hypothèse, non preuve :** Les différences de priorisation et placement peuvent expliquer les écarts ; ce mécanisme n'est pas isolé causalement.

**5. Limites :** N réduit par taille ; chevauchement de subgraphs et répétitions non indépendantes ; tailles 26 uniquement 1000Genome.

### 01_distribution_pooled_all9

**1. Représentation :** Distributions de makespan par taille réelle ; boxplots, médianes, moyennes et points réels.

**2. Calcul :** Boxplots et points calculés directement sur les mêmes fingerprints/configurations/délais ; moyenne PPO par condition seulement.

**3. Résultat observé :** Sur les conditions de cette figure, réduction agrégée du PPO cross-seed mean face à FCFS + MF : -16.571 %. Les distributions exposent aussi les cas défavorables, sans pooling de seeds en faux échantillons indépendants.

**4. Pourquoi ? Hypothèse, non preuve :** Les différences de priorisation et placement peuvent expliquer les écarts ; ce mécanisme n'est pas isolé causalement.

**5. Limites :** N réduit par taille ; chevauchement de subgraphs et répétitions non indépendantes ; tailles 26 uniquement 1000Genome.

### 02_normalized_random

**1. Représentation :** Tableaux de makespan normalisé selon deux estimateurs appariés.

**2. Calcul :** Division des moyennes appariées ou moyenne des ratios individuels, publiées séparément en CSV/LaTeX.

**3. Résultat observé :** La normalisation change le repère mais pas les makespans ; les deux estimateurs ne sont pas interchangeables.

**4. Pourquoi ? Hypothèse, non preuve :** Les écarts entre estimateurs reflètent des pondérations différentes des cas courts et longs, pas une nouvelle performance.

**5. Limites :** Pas de test de significance ; N=26 est un groupe de provenance particulier, non un point interpolé.

### 02_normalized_fcfs_mf

**1. Représentation :** Tableaux de makespan normalisé selon deux estimateurs appariés.

**2. Calcul :** Division des moyennes appariées ou moyenne des ratios individuels, publiées séparément en CSV/LaTeX.

**3. Résultat observé :** La normalisation change le repère mais pas les makespans ; les deux estimateurs ne sont pas interchangeables.

**4. Pourquoi ? Hypothèse, non preuve :** Les écarts entre estimateurs reflètent des pondérations différentes des cas courts et longs, pas une nouvelle performance.

**5. Limites :** Pas de test de significance ; N=26 est un groupe de provenance particulier, non un point interpolé.

### 03_utilization_montage_cluster

**1. Représentation :** Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.

**2. Calcul :** Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.

**3. Résultat observé :** Makespans observés sur ce cas : FCFS + MF 35.59 s; Joint MF 35.62 s; Random 35.52 s; PPO 1234 30.10 s; PPO 2345 35.10 s; PPO 3456 35.05 s. Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.

**4. Pourquoi ? Hypothèse, non preuve :** Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.

**5. Limites :** Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.

### 03_utilization_montage_edge_cloud

**1. Représentation :** Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.

**2. Calcul :** Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.

**3. Résultat observé :** Makespans observés sur ce cas : FCFS + MF 35.59 s; Joint MF 35.62 s; Random 35.52 s; PPO 1234 30.10 s; PPO 2345 35.10 s; PPO 3456 35.05 s. Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.

**4. Pourquoi ? Hypothèse, non preuve :** Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.

**5. Limites :** Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.

### 03_utilization_epigenomics_cluster

**1. Représentation :** Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.

**2. Calcul :** Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.

**3. Résultat observé :** Makespans observés sur ce cas : FCFS + MF 143.04 s; Joint MF 155.70 s; Random 145.56 s; PPO 1234 146.02 s; PPO 2345 142.92 s; PPO 3456 137.83 s. Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.

**4. Pourquoi ? Hypothèse, non preuve :** Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.

**5. Limites :** Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.

### 03_utilization_epigenomics_edge_cloud

**1. Représentation :** Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.

**2. Calcul :** Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.

**3. Résultat observé :** Makespans observés sur ce cas : FCFS + MF 143.04 s; Joint MF 155.70 s; Random 145.56 s; PPO 1234 146.02 s; PPO 2345 142.92 s; PPO 3456 137.83 s. Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.

**4. Pourquoi ? Hypothèse, non preuve :** Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.

**5. Limites :** Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.

### 03_utilization_1000genome_cluster

**1. Représentation :** Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.

**2. Calcul :** Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.

**3. Résultat observé :** Makespans observés sur ce cas : FCFS + MF 270.90 s; Joint MF 335.29 s; Random 317.31 s; PPO 1234 330.29 s; PPO 2345 326.29 s; PPO 3456 284.79 s. Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.

**4. Pourquoi ? Hypothèse, non preuve :** Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.

**5. Limites :** Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.

### 03_utilization_1000genome_edge_cloud

**1. Représentation :** Utilisation CPU/memory active au cours du temps pour un workflow sélectionné sans performance.

**2. Calcul :** Somme des demandes des tâches en cours sur chaque intervalle événementiel, divisée par la capacité totale du cluster/tier ; intégration exacte.

**3. Résultat observé :** Makespans observés sur ce cas : FCFS + MF 270.90 s; Joint MF 335.29 s; Random 317.31 s; PPO 1234 330.29 s; PPO 2345 326.29 s; PPO 3456 284.79 s. Les tableaux de chaque figure donnent les moyennes temporelles par ressource/tier, sans inférer une causalité depuis une seule courbe.

**4. Pourquoi ? Hypothèse, non preuve :** Une occupation différente peut venir du parallélisme, placement ou temps d'attente ; la courbe ne départage pas causalement ces mécanismes.

**5. Limites :** Une seule extraction par famille ; resource demands synthétiques. Instants de réservation absents. Aucune courbe artificielle déduite d'un agrégat.

### 04_random_utilization

**1. Représentation :** Utilisation active de Random sur les mêmes workloads et conditions.

**2. Calcul :** Même reconstruction événementielle, mêmes workflows et conditions ; random seeds originales préservées.

**3. Résultat observé :** Random (CPU/memory time-weighted, makespan) : montage 28.84/16.24 %, 35.52 s; epigenomics 71.65/35.59 %, 145.56 s; 1000genome 54.48/35.02 %, 317.31 s. Aucune hypothèse de moindre utilisation n'est imposée.

**4. Pourquoi ? Hypothèse, non preuve :** Le placement aléatoire peut concentrer ou disperser le travail ; une utilisation plus élevée ne garantit pas un meilleur makespan.

**5. Limites :** Une seule réalisation random par condition, pas une distribution de seeds random ; pas de mesures matérielles.

### 05_controlled_ablations

**1. Représentation :** Comparaison contrôlée des interventions PPO sur development uniquement.

**2. Calcul :** Moyennes finales vérifiées contre les 96 cas ; différences appariées puis moyennées par fingerprint ; sustained = médiane des neuf validations finales.

**3. Résultat observé :** C_decay améliore le contrôle et satisfait les critères development ; B_mixed ne satisfait pas le seuil. C final moyen 76.539 s reste supérieur à FCFS + Min-Finish 74.285 s.

**4. Pourquoi ? Hypothèse, non preuve :** Le learning-rate decay est compatible avec une meilleure stabilité empirique, sans preuve de convergence ni mécanisme causal supplémentaire.

**5. Limites :** Trois seeds, grille development réutilisée pour sélection ; aucun held-out dans cette figure ; pas d'architecture GCN/MCTS.

### 06_learning_curves

**1. Représentation :** Learning curves development par arm et seed.

**2. Calcul :** Lecture des validation_log.json historiques ; chaque moyenne recalculée et vérifiée contre ses 96 cas, sans lissage.

**3. Résultat observé :** Les trajectoires development diffèrent entre seeds ; le gain de C_decay en validation ne garantit pas une supériorité held-out.

**4. Pourquoi ? Hypothèse, non preuve :** La décroissance du learning rate peut réduire certaines oscillations, hypothèse non démontrée par la seule figure.

**5. Limites :** Évaluations répétées de la même grille development ; pas de convergence prouvée.

### 07_pressure_delay_family

**1. Représentation :** Makespan selon infrastructure, délai et famille.

**2. Calcul :** Moyennes des conditions appariées, puis trois seeds moyennées pour PPO ; aucune suppression de cas.

**3. Résultat observé :** PPO collectif reste défavorable à FCFS + MF ; le déficit agrégé est de 32.545/20.400/7.201 % en A/B/C et maximal sur 1000Genome.

**4. Pourquoi ? Hypothèse, non preuve :** La pression peut réduire la liberté de placement ; cela pourrait limiter certains mauvais choix, sans identification causale.

**5. Limites :** Pooling de mesures répétées, composition variable entre familles ; pas d'incertitude IID.

### 08_placement_communication

**1. Représentation :** Placement Edge/Cloud et coûts cumulés de communication.

**2. Calcul :** Fractions Edge calculées par cas puis moyennées ; sommes de dépendances déjà enregistrées, moyennées entre conditions.

**3. Résultat observé :** PPO moyen transfère 52.821 MB contre 47.472 MB pour FCFS + MF, avec davantage de placement Edge ; pas de gain global de communication.

**4. Pourquoi ? Hypothèse, non preuve :** Un placement plus réparti peut multiplier les transferts, mais les graphes et décisions individuels sont nécessaires pour expliquer chaque cas.

**5. Limites :** Demandes et réseau simulés ; cumul de délais non équivalent au temps critique ; pas de congestion mesurée.

### 09_computation_overhead

**1. Représentation :** Temps réel de calcul du scheduler et de simulation.

**2. Calcul :** Ratio des sommes temps/décisions, et moyenne wall-clock par cas ; pas de confusion avec makespan.

**3. Résultat observé :** PPO moyen 0.8413 ms/décision contre 0.0153 ms pour FCFS + MF, soit environ 55 fois plus.

**4. Pourquoi ? Hypothèse, non preuve :** Feature engineering et inférence neurale expliquent plausiblement une part du surcoût, sans profilage causal séparé.

**5. Limites :** CPU partagé et ordre fixe ; pas de benchmark Kubernetes, GPU, énergie ou coût réel.

### 10_heldout_paired_improvements

**1. Représentation :** Réductions relatives appariées held-out, toutes seeds et familles.

**2. Calcul :** Ratio apparié par condition, pas ratio des moyennes ; toutes les trois seeds et tous les outcomes retenus.

**3. Résultat observé :** 237 comparaisons favorables, 228 égales et 561 défavorables face à la référence sur 1026 seed-conditions ; déficit marqué sur 1000Genome.

**4. Pourquoi ? Hypothèse, non preuve :** Le décalage entre training synthétique et certains scientific workflows est une hypothèse, non une cause établie par ces distributions.

**5. Limites :** Trois source instances/famille et trois seeds ; aucune inference IID ni significance revendiquée.

## Reproduction et contrôle

Depuis la racine du dépôt (un nouveau dossier timestampé est créé à chaque exécution) :

```powershell
python -B generate_lore_style_figures.py
python -B generate_lore_style_figures.py --verify-output results\phase10_lore_style_figures\20261204T170808684637Z
python -B -m unittest discover -s tests -p test_lore_figures.py
```

Tous les CSV source des figures sont dans figure_data ; les quatre tables normalisées CSV/LaTeX dans tables. Input/output SHA-256, versions, règle de sélection, palettes, jitter et commandes sont enregistrés. Le script refuse un dossier existant. Les artifacts historiques ne sont jamais réécrits.

**Assessment : PASS pour la visualisation demandée et l'analyse du PDF fourni**, sous les contrôles de validation. Les reserved utilization curves restent indisponibles, sans bloquer les courbes actives demandées. Les courbes actives ne nécessitent aucune collecte supplémentaire. Simulation scientifique uniquement, pas de déploiement Kubernetes réel, pas de preuve de convergence ni statistical significance. Aucune rédaction/modification de Chapter 4, aucun commit/push.
