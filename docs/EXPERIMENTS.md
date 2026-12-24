# Journal d'expériences

Chaque essai d'entraînement est noté ici : ce qu'on a changé, le résultat, et ce qu'on en conclut, y compris les essais ratés.
Les résultats bruts sont dans `runs/<nom>/` (non poussé, gardé en local) et résumés dans `runs/summary.csv`. Les réglages de chaque essai sont dans `configs/`.

## Lire les chiffres

- **Machine** : i5-1235U, 12 threads, 14 Go de RAM, Python 3.14, numpy 2.5.4 (OpenBLAS). Plusieurs essais tournaient souvent en parallèle : les temps servent d'ordre de grandeur.
- **Phase 1 (essais 001 à 016, 018)** : échantillon de 40 004 positions d'entraînement, validation de 4 998 positions. Sur si peu de positions, la marge d'erreur est d'environ ±1,4 point : **un écart de moins de 2 points n'est pas une preuve**.
- **Phase 2 (essais 017, 019 à 025)** : jeu officiel complet, validation de 71 554 positions, marge d'environ ±0,2 point. Les essais 023 à 025 ont tourné sur un second PC (WSL Ubuntu, 16 threads).
- La validation sert à tout choisir. Le test ne sert qu'aux réseaux finaux : une fois pour l'ancien (essai 020), une fois pour le nouveau (essai 026).
- **Colonne « Accuracy val. »** : score de la meilleure epoch (plus faible coût de validation). Sans `patience`, le macro F1 et les rappels sont mesurés sur les poids de la **dernière** epoch, donc sur des poids plus surappris. C'est pourquoi 017_size_100pct affiche 82,6 % ici, mais 83,0 % dans `scores.json`. Avec `patience` (021, 022, 019), tous les chiffres viennent des mêmes poids.
- Rappel N / C / M : rappel de `Nothing` / `Check` / `Checkmate`.
- Sauf mention contraire, chaque essai change un seul réglage par rapport à la référence 001. La référence n'a pas été mise à jour entre les séries, pour garder des comparaisons directes. Les essais 019, 021 et 022 combinent volontairement plusieurs réglages.

## Résumé

![Progression](images/14_progression.png)

| Étape | Accuracy sur la validation officielle |
|---|---:|
| Référence sur le jeu officiel complet (`017_size_100pct`) | 82,6 % |
| + encodage retourné (`021_flipped`) | 88,0 % |
| + 512-256, dropout 0,2, L2 1e-4 (`021_flipped_reg_512`) | 92,7 % |
| + positions Lichess (`022_combined_512`) | 93,9 % |
| + 52 % de positions en plus (`023_combined_v3`, non retenu) | 93,7 % |
| Cases attaquées en entrée, jeu officiel seul (`024_attacks_512`) | 95,6 % |
| + 3,48 M positions (`025_attacks_combined_512`) | **96,1 %** |
| Ancien réseau final sur le test (essai 020) | 93,76 % |
| **Nouveau réseau final sur le test (essai 026)** | **95,94 %** |

## Essai 001 — Référence

- **Réglage** : `781 → 256 → 128 → 3`, ReLU, softmax, cross-entropy, Adam 0,001, batch 256, 20 epochs, He, sans protection.
- **Résultat** : 61,3 % à l'epoch 3, puis le coût de validation monte alors que l'accuracy d'entraînement atteint 100 %.
- **Conclusion** : le réseau apprend par cœur 40 000 positions. C'est le point de comparaison de la phase 1.

![Référence](images/01_reference.png)

## Essai 002 — Learning rate

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `002_lr_0.01` | 0,01 | 62,1 % | 0,594 | 0,68 / 0,55 / 0,53 | 0,045 | 2 / 20 | 11,0 |
| `002_lr_0.003` | 0,003 | 61,7 % | 0,609 | 0,69 / 0,55 / 0,58 | 0,048 | 2 / 20 | 11,5 |
| `001_baseline` | 0,001 (référence) | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `002_lr_0.0003` | 0,0003 | 60,5 % | 0,595 | 0,69 / 0,53 / 0,55 | 0,131 | 7 / 20 | 11,4 |
| `002_lr_0.0001` | 0,0001 | 59,9 % | 0,594 | 0,74 / 0,48 / 0,56 | 0,098 | 14 / 20 | 11,3 |

- **Conclusion** : plus le pas est grand, plus le surapprentissage arrive tôt. 0,0001 est stable mais lent. Les scores restent dans la marge d'erreur sauf 0,0001 : on garde 0,001.

![Learning rates](images/02_learning_rates.png)

## Essai 003 — Taille de batch

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `003_batch_32` | 32 | 62,4 % | 0,605 | 0,70 / 0,55 / 0,55 | 0,045 | 2 / 20 | 33,5 |
| `003_batch_128` | 128 | 62,2 % | 0,608 | 0,71 / 0,49 / 0,62 | 0,101 | 3 / 20 | 15,8 |
| `001_baseline` | référence | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `003_batch_512` | 512 | 60,8 % | 0,611 | 0,70 / 0,55 / 0,57 | 0,104 | 4 / 20 | 9,4 |
| `003_batch_1024` | 1024 | 60,6 % | 0,610 | 0,71 / 0,53 / 0,58 | 0,101 | 5 / 20 | 9,0 |

- **Conclusion** : le score change peu (à la limite de la marge), le temps beaucoup : 33,5 s par epoch à 32, 9,0 s à 1024. On garde 256 comme compromis.

![Score](images/03_batch_accuracy.png) ![Temps](images/03_batch_time.png)

## Essai 004 — Optimiseur

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `004_sgd` | SGD 0,01 | 48,2 % | 0,430 | 0,76 / 0,31 / 0,24 | 0,019 | 20 / 20 | 9,9 |
| `004_sgd_momentum` | SGD + momentum 0,9 | 58,2 % | 0,573 | 0,69 / 0,54 / 0,47 | 0,077 | 11 / 20 | 11,0 |
| `001_baseline` | Adam 0,001 | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |

- **Conclusion** : Adam converge dès les premières epochs. SGD seul monte encore à l'epoch 20, il n'a pas convergé. On garde Adam.

![Optimiseurs](images/04_optimizers.png)

## Essai 005 — Initialisation

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `001_baseline` | He | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `005_init_xavier` | Xavier | 61,9 % | 0,615 | 0,70 / 0,55 / 0,58 | 0,077 | 3 / 20 | 12,7 |
| `005_init_lecun` | LeCun | 62,4 % | 0,622 | 0,71 / 0,55 / 0,59 | 0,073 | 3 / 20 | 14,6 |
| `005_init_naive` | Naïve | 45,4 % | 0,442 | 0,53 / 0,40 / 0,40 | 0,215 | 20 / 20 | 13,9 |

- **Conclusion** : He, Xavier et LeCun sont indiscernables ici. L'initialisation naïve part d'un coût de 16 et reste à 10,3 après 20 epochs. On garde He, adaptée à ReLU.

![Initialisations](images/05_inits.png)

## Essai 006 — Activations cachées

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `001_baseline` | ReLU | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `006_tanh` | tanh | 64,3 % | 0,621 | 0,72 / 0,53 / 0,60 | 0,083 | 12 / 20 | 15,3 |
| `006_sigmoid` | Sigmoïde | 58,2 % | 0,568 | 0,70 / 0,50 / 0,49 | 0,018 | 20 / 20 | 16,4 |

- **Conclusion** : la sigmoïde est la plus lente et la moins bonne. tanh dépasse ReLU de 3 points sur l'échantillon. **Ce gain n'a pas été vérifié sur le jeu complet** : le réseau final reste en ReLU, et tanh reste une piste.

![Activations](images/06_activations.png)

## Essais 007 et 008 — Largeur et profondeur

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `007_width_128_64` | 128-64 | 61,4 % | 0,594 | 0,69 / 0,52 / 0,57 | 0,083 | 4 / 20 | 7,0 |
| `001_baseline` | référence | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `007_width_512_256` | 512-256 | 60,5 % | 0,603 | 0,71 / 0,52 / 0,57 | 0,039 | 2 / 20 | 28,0 |
| `007_width_1024_512` | 1024-512 | 60,9 % | 0,597 | 0,77 / 0,46 / 0,56 | 0,054 | 2 / 20 | 70,8 |
| `008_depth_0` | aucune couche cachée | 57,8 % | 0,559 | 0,75 / 0,43 / 0,48 | 0,018 | 20 / 20 | 1,5 |
| `008_depth_1` | 256 | 63,1 % | 0,629 | 0,74 / 0,52 / 0,62 | 0,173 | 7 / 20 | 11,8 |
| `008_depth_3` | 256-128-64 | 60,6 % | 0,595 | 0,64 / 0,57 / 0,58 | 0,021 | 2 / 20 | 14,9 |
| `008_depth_4` | 512-256-128-64 | 61,4 % | 0,616 | 0,65 / 0,59 / 0,59 | 0,028 | 2 / 20 | 31,1 |

- **Conclusion** : sans couche cachée, le réseau plafonne à 57,8 %. Au-delà d'une couche, la capacité n'aide pas sur 40 000 positions : le manque de données limite le score. Sur le jeu complet, 512-256 protégé est au contraire le meilleur réglage testé (essai 021).

![Capacité](images/07_capacity.png)

## Essais 009 à 012 — Surapprentissage et protections

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `009_long` | 60 epochs sans protection | 61,3 % | 0,612 | 0,70 / 0,54 / 0,59 | 0,078 | 3 / 60 | 14,1 |
| `010_patience_3` | patience 3 | 61,3 % | 0,600 | 0,75 / 0,46 / 0,60 | 0,078 | 3 / 6 | 14,7 |
| `010_patience_5` | patience 5 | 61,3 % | 0,600 | 0,75 / 0,46 / 0,60 | 0,078 | 3 / 8 | 13,8 |
| `010_patience_10` | patience 10 | 61,3 % | 0,600 | 0,75 / 0,46 / 0,60 | 0,078 | 3 / 13 | 13,5 |
| `011_dropout_0.1` | dropout 0,1 | 61,0 % | 0,615 | 0,70 / 0,56 / 0,57 | 0,061 | 3 / 60 | 11,8 |
| `011_dropout_0.3` | dropout 0,3 | 61,9 % | 0,621 | 0,71 / 0,59 / 0,55 | 0,092 | 5 / 60 | 10,8 |
| `011_dropout_0.5` | dropout 0,5 | 61,7 % | 0,624 | 0,70 / 0,65 / 0,50 | 0,081 | 7 / 60 | 8,7 |
| `012_l2_1e-5` | L2 1e-5 | 61,9 % | 0,619 | 0,71 / 0,54 / 0,60 | 0,072 | 3 / 60 | 8,4 |
| `012_l2_1e-4` | L2 1e-4 | 61,5 % | 0,624 | 0,71 / 0,54 / 0,61 | 0,073 | 3 / 60 | 8,5 |
| `012_l2_1e-3` | L2 1e-3 | 62,4 % | 0,631 | 0,75 / 0,51 / 0,63 | 0,087 | 4 / 60 | 8,5 |

- **009** : l'accuracy d'entraînement atteint 100 %, et le coût de validation passe de 0,82 à environ 3,4.
- **010** : l'arrêt anticipé stoppe aux epochs 6, 8 et 13, et restaure les poids de l'epoch 3. Il évite le temps perdu et la dégradation, sans gagner de score.
- **011 et 012** : la remontée du coût est très réduite, surtout avec L2 1e-3. Le score de la phase 1 reste dans la marge d'erreur (61 à 62 %).
- **Conclusion** : on garde l'arrêt anticipé, le dropout et L2. Le gain réel apparaît avec plus de données : à l'essai 021, l'écart train-val tombe à 0,009.

![Surapprentissage](images/08_overfitting.png) ![Protections](images/08_protections.png)

## Essai 013 — Décroissance du learning rate

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `001_baseline` | référence | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `013_lr_step` | step ×0,5 toutes les 5 epochs | 61,3 % | 0,615 | 0,70 / 0,55 / 0,58 | 0,078 | 3 / 20 | 7,8 |
| `013_lr_exponential` | exponentielle | 61,6 % | 0,604 | 0,69 / 0,54 / 0,57 | 0,074 | 3 / 20 | 7,7 |

- **Conclusion** : aucun gain mesurable. Non retenu.

## Essai 014 — Poids des classes

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `001_baseline` | référence | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `014_class_weights` | balanced | 61,3 % | 0,606 | 0,70 / 0,54 / 0,58 | 0,075 | 3 / 20 | 8,0 |

- **Conclusion** : aucun gain, y compris sur le rappel de `Checkmate`. Non retenu.

![Poids des classes](images/10_class_weights.png)

## Essai 015 — Encodage

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `001_baseline` | onehot-781 | 61,3 % | 0,611 | 0,70 / 0,54 / 0,58 | 0,078 | 3 / 20 | 11,5 |
| `015_encoding_flipped` | flipped-781 | 66,2 % | 0,686 | 0,77 / 0,62 / 0,66 | 0,067 | 3 / 20 | 7,3 |
| `015_encoding_no_castling` | no-castling-769 | 60,7 % | 0,615 | 0,71 / 0,55 / 0,58 | 0,089 | 3 / 20 | 6,7 |

- **Conclusion** : voir la position du point de vue du camp au trait apporte 4,9 points : c'est le seul gain net de la phase 1. Le problème est le même pour les deux couleurs, et le réseau n'a plus à l'apprendre deux fois. Retirer les roques et la prise en passant ne change rien de mesurable. **Retenu : flipped-781.**

## Essai 016 — 3 classes ou 5 classes

- **Résultat** : 5 sorties, 63,2 %, contre 61,3 % pour 3 sorties. L'écart est à la limite de la marge d'erreur, et cet essai **ne montre donc pas d'avantage aux 3 classes**.
- **Conclusion** : on garde 3 classes pour une raison de fond : dans les 423 019 lignes officielles avec une couleur, celle-ci se déduit toujours du trait, sans aucune exception (le camp qui ne joue pas donne l'échec ou le mat). Cette règle est exacte par construction : le réseau n'a pas à l'apprendre, et le format final a exactement le même score que les 3 classes (vérifié sur le réseau de base et le réseau final).

## Essai 017 — Taille du jeu d'entraînement

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `017_size_010pct` | 10 % | 62,9 % | 0,628 | 0,72 / 0,53 / 0,63 | 0,072 | 3 / 20 | 12,1 |
| `017_size_025pct` | 25 % | 69,0 % | 0,691 | 0,80 / 0,61 / 0,64 | 0,049 | 3 / 20 | 22,8 |
| `017_size_050pct` | 50 % | 76,0 % | 0,757 | 0,85 / 0,67 / 0,74 | 0,068 | 4 / 20 | 41,5 |
| `017_size_100pct` | 100 % | 82,6 % | 0,822 | 0,89 / 0,79 / 0,78 | 0,055 | 5 / 20 | 68,9 |

- **Conclusion** : chaque doublement fait gagner 6 à 7 points, et la courbe ne plafonne pas à 100 %. **Plus de données devrait encore aider**, ce qui justifie l'essai 022. L'essai 023 montre ensuite que ce gain s'arrête vers 94 %.

![Taille du dataset](images/11_dataset_size.png)

## Essai 018 — Recherche aléatoire

20 configurations tirées au hasard, sur l'échantillon. Détail : `runs/018_search_results.json`.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `018_search_02` | 256, lr 0,003, batch 64, dropout 0,2, L2 1e-3 | 65,1 % | 0,640 | 0,78 / 0,50 / 0,64 | 0,041 | 25 / 25 | 35,9 |
| `018_search_18` | 256-128, lr 0,003, batch 256, dropout 0,2, L2 1e-3, décroissance 0,9 | 64,2 % | 0,640 | 0,68 / 0,61 / 0,63 | 0,118 | 6 / 10 | 8,2 |

- **Conclusion** : les meilleures configurations combinent dropout 0,2 et L2, mais plafonnent à 0,640 de macro F1. Sur l'échantillon, la recherche gagne moins que le seul changement d'encodage (0,686).

![Recherche](images/12_search.png)

## Essai 021 — Confirmation sur le jeu complet

Combine plusieurs réglages, d'après les phases précédentes.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `017_size_100pct` | référence, pour comparer | 82,6 % | 0,822 | 0,89 / 0,79 / 0,78 | 0,055 | 5 / 20 | 68,9 |
| `021_flipped` | flipped-781, patience 5 | 88,0 % | 0,874 | 0,91 / 0,86 / 0,86 | 0,033 | 4 / 9 | 71,4 |
| `021_flipped_reg_512` | flipped-781, 512-256, dropout 0,2, L2 1e-4, patience 5 | 92,7 % | 0,921 | 0,96 / 0,89 / 0,92 | 0,009 | 28 / 30 | 1272,9 |

- **Conclusion** : l'encodage confirme son gain (+5,4 points). La capacité protégée apporte encore +4,7 points, sans qu'on puisse répartir ce gain entre les trois changements. L'écart train-val reste de 0,009.
- **Temps** : les 38 186 s de `021_flipped_reg_512` sont gonflées par un bug (voir « Incidents »). Le score n'en dépend pas.

## Essai 022 — Positions Lichess en plus

- **Changement** : même réglage que `021_flipped_reg_512`, avec 1 720 021 positions Lichess ajoutées à l'entraînement (2 292 472 au total). 1 571 positions déjà présentes ont été écartées, dont celles de la validation et du test officiels (0 position commune vérifiée). Le score reste mesuré sur la validation officielle.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `021_flipped_reg_512` | 572 451 positions | 92,7 % | 0,921 | 0,96 / 0,89 / 0,92 | 0,009 | 28 / 30 | 1272,9 |
| `022_combined_512` | 2 292 472 positions | 93,9 % | 0,934 | 0,96 / 0,90 / 0,96 | 0,000 | 16 / 21 | 523,5 |

- **Conclusion** : +1,2 point, surtout sur le rappel de `Checkmate` (0,92 → 0,96). L'écart train-val est nul (0,0001). **Retenu pour le réseau final.**

## Essai 019 — Stabilité

- **Changement** : même réglage que `021_flipped_reg_512` (seed 42), avec les seeds 1, 2 et 3. Pour rester abordable, l'essai porte sur le jeu officiel seul (572 451 positions), pas sur les données combinées du réseau final : **la stabilité de 022 lui-même n'est pas mesurée**.

| Seed | Accuracy val. | Macro F1 |
|---:|---:|---:|
| 42 (`021_flipped_reg_512`) | 92,70 % | 0,921 |
| 1 | 92,77 % | 0,922 |
| 2 | 92,66 % | 0,921 |
| 3 | 93,03 % | 0,925 |
| **Moyenne ± écart-type** | **92,79 % ± 0,17** | **0,922 ± 0,002** |

- **Conclusion** : le résultat n'est pas un coup de chance. L'écart entre seeds est bien plus petit que le gain de chaque étape. Le gain de 022 (+1,2 point) dépasse aussi cette variation. Avec le correctif, chaque epoch reste à 200 s environ, soit 1,7 h au lieu de 10,6 h pour le même réglage.

## Essai 020 — Ancien réseau final (remplacé par l'essai 026)

- **Choix** : `runs/022_combined_512/best.nn`, le meilleur sur la validation, copié sans réentraînement dans `my_torch_network_final.nn`. Epoch 16, 2,9 Mo.
- **Remarque** : la validation officielle a servi à l'arrêt anticipé et au choix du réseau, donc son score peut être légèrement optimiste. Celui du test ne l'est pas : 93,76 %, contre 93,85 %.

| Sur le test (71 554 positions) | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Nothing | 0,984 | 0,960 | 0,972 |
| Check | 0,931 | 0,895 | 0,913 |
| Checkmate | 0,874 | 0,960 | 0,915 |

- **Accuracy 93,76 %, macro F1 0,933.** Blancs au trait 94,0 %, noirs au trait 93,6 %. La confusion la plus fréquente : un `Check` pris pour un `Checkmate` (2 161 cas), car distinguer les deux demande de vérifier toutes les parades.
- **Le test a été lancé deux fois** (voir « Incidents ») : le premier passage, avec un mauvais encodage, n'a servi à aucune décision. Le réseau était figé avant, et son empreinte est dans `runs/020_final/test_used_once.txt`.

![Confusion](images/09_confusion_final.png) ![Par nombre de pièces](images/13_by_pieces.png)

## Essai 023 — Encore plus de positions (non retenu)

### La question

Le réseau final fait 93,9 % sur la validation, et on vise 95 %. L'essai 017 montre que chaque doublement des données faisait gagner 6 à 7 points, et l'essai 022 (+1,2 point avec les positions Lichess) allait dans le même sens. **Question : si on ajoute encore beaucoup de positions, le score continue-t-il de monter ?**

- **Hypothèse** : oui, d'environ +0,5 à +1 point, si le réseau est encore limité par la quantité de données.
- **Méthode** : un seul changement par rapport à `022_combined_512` : la quantité de positions d'entraînement. Même réglage (`configs/022_combined_512.conf`), même seed 42, même validation officielle. Si le score change, ce ne peut être qu'à cause des données.
- Le prof a confirmé qu'on avait le droit de générer d'autres positions que celles du jeu officiel.

### Étape 0 : vérifier la chaîne sur le second PC

Avant de lancer plusieurs heures de calcul sur un autre PC (WSL Ubuntu, 16 threads, Python 3.12.3, numpy 2.5.4, commit `7d081ef`), on a lancé un entraînement court pour vérifier que tout fonctionne de bout en bout.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `001_reg512_100k` | `021_flipped_reg_512`, échantillon de 80 004 positions | 73,8 % | 0,731 | 0,84 / 0,65 / 0,69 | 0,076 | 4 / 9 | 24,9 |

- La validation de cet essai est un échantillon de 10 000 positions, pas la validation officielle : son score ne se compare pas directement aux autres.
- Le réseau surapprend dès l'epoch 4 : 81,4 % à l'entraînement contre 73,8 % en validation, et l'arrêt anticipé stoppe à l'epoch 9. C'est attendu avec si peu de positions : même conclusion que l'essai 017.
- **Conclusion** : la chaîne marche sur ce PC, on peut lancer le gros essai. Les dossiers de `runs/` sont numérotés par machine : sur ce PC, ce test porte le numéro 001 et l'essai 023 est rangé dans `runs/002_combined_v3/`.

### Étape 1 : générer les nouvelles positions

Tout est enchaîné par un seul script lancé pour la nuit (`ameliorer.sh`, hors du dépôt). Il saute une étape si son résultat existe déjà.

1. **Jeu officiel** : `scripts/prepare_data.py`, inchangé (seed 42, découpage 80 / 10 / 10).
2. **Parties réelles** : les 6 fichiers Lichess de janvier à juin 2013 (741 Mo de PGN une fois décompressés), contre janvier à mars seulement pour l'essai 022.
3. **Génération** : `scripts/generate_dataset.py --pgn lichess_2013_h1.pgn --random-games 6000 --random-boards 200000 --per-class 1500000 --out data/v3 --jobs 14`. Environ 960 000 parties réelles lues, plus 6 000 parties et 200 000 plateaux tirés au hasard. Chaque position est étiquetée par `scripts/chess_rules.py`, notre propre moteur de règles.
4. **Équilibrage** : on avait demandé 1 500 000 positions par classe, mais on en obtient **970 262 par classe**. Le script prend autant de positions dans chaque classe que la plus rare en contient, car les mats sont rares dans de vraies parties. On obtient donc 2 910 786 positions d'entraînement.
5. **Fusion** : `scripts/merge_data.py --extra data/v3/train.txt --out data/combined_v3`. Les 572 451 positions officielles sont gardées, et 2 909 061 positions générées sont ajoutées. 1 725 positions en double sont écartées. Les 143 108 positions de la validation et du test officiels sont protégées : aucune ne peut se retrouver dans l'entraînement.

| | Essai 022 | Essai 023 |
|---|---:|---:|
| Positions d'entraînement | 2 292 472 | **3 481 512** (+52 %) |
| Nothing / Check / Checkmate | — | 1 208 106 / 1 168 567 / 1 104 839 |
| Validation (officielle, inchangée) | 71 554 | 71 554 |

On visait environ ×2, on a obtenu +52 %, à cause de l'équilibrage. La colonne `changement` de `runs/summary.csv` dit encore « 2x » : c'est l'objectif de départ, pas le résultat.

### Étape 2 : entraîner

`scripts/train.py configs/022_combined_512.conf --name combined_v3 --data data/combined_v3 --reference 022_combined_512`. 22 epochs en 10 940 s (3 h 02), soit 497 s par epoch. L'arrêt anticipé (patience 5) a gardé l'epoch 17.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `022_combined_512` | 2 292 472 positions | **93,9 %** | **0,934** | 0,96 / 0,90 / 0,96 | 0,000 | 16 / 21 | 523,5 |
| `023_combined_v3` | 3 481 512 positions | 93,7 % | 0,932 | 0,96 / 0,89 / 0,97 | 0,004 | 17 / 22 | 497,3 |

- Blancs au trait 94,0 %, noirs au trait 93,4 %.
- Par nombre de pièces : 95,7 % jusqu'à 10 pièces, 92,8 % de 11 à 20, 92,5 % au-delà de 20.

![Courbes de l'essai 023](images/15_more_data.png) ![Confusion de l'essai 023](images/16_confusion_023.png)

### Lecture du résultat

**1. Le score n'a pas bougé.** 93,67 % contre 93,9 %, soit −0,2 point. C'est la marge d'erreur de la validation (±0,2 point) et l'écart entre deux seeds (0,17, essai 019). **Avec 52 % de positions en plus, le réseau ne fait ni mieux ni moins bien.**

**2. Pourquoi : le réseau a atteint son plafond.** Il y a deux façons pour un réseau de rater des positions :

| | Surapprentissage (variance) | Plafond (biais) |
|---|---|---|
| Ce qu'on observe | très bon à l'entraînement, nettement moins bon en validation | les deux scores sont proches et ne montent plus |
| Exemple dans ce journal | essai 001 : 100 % contre 61 % | essai 023 : 94,1 % contre 93,7 % |
| Ce qui aide | plus de données, dropout, L2 | un réseau plus gros, ou de meilleures entrées |

Dans l'essai 023, le réseau ne fait que 94,1 % **sur les positions qu'il a apprises**. Son coût d'entraînement ne baisse presque plus depuis l'epoch 10 (0,168 à l'epoch 10, 0,166 à l'epoch 22). Il n'arrive même pas à mieux apprendre ses propres exemples : lui en donner davantage ne peut pas l'aider. Une analogie : un élève qui n'a pas compris la méthode ne progresse pas en faisant 1 000 exercices de plus.

Ce résultat ne contredit pas l'essai 017. À 572 000 positions, le réseau surapprenait encore, et les données l'aidaient. Entre 2,3 et 3,5 millions, ce n'est plus le cas : **la courbe de l'essai 017 plafonne vers 94 % avec ce réseau et cet encodage.**

**3. Où sont les erreurs.** La même erreur domine que pour le réseau final : **2 288 `Check` pris pour des `Checkmate`**, soit 9,2 % des échecs. Le rappel de `Check` baisse même un peu (0,90 → 0,89).

- Pour dire « mat », il faut vérifier que **toutes** les parades échouent : aucune case libre et non attaquée pour le roi, aucune prise de la pièce qui donne l'échec, aucune pièce à interposer.
- Le réseau ne reçoit que **l'emplacement des pièces** (encodage `flipped-781`). Il doit deviner seul quelles cases sont attaquées, y compris par les fous, tours et dames dont la ligne peut être coupée par une autre pièce. Deux couches denses le font mal.
- Les chiffres par nombre de pièces vont dans ce sens : 95,7 % jusqu'à 10 pièces, 92,5 % au-delà de 20. Plus il y a de pièces, plus il y a de lignes coupées à prendre en compte.

### Conclusion et décision

- **Hypothèse rejetée** : plus de données n'améliore plus le réseau. Le réglage de l'essai 022 est à son plafond, autour de 94 %.
- **Le réseau final ne change pas** (essai 020). `runs/002_combined_v3/best.nn` est gardé en local, il n'est pas utilisé.
- **Le test n'a pas été utilisé** : il est réservé au réseau final. S'en servir pour choisir entre deux réseaux rendrait son score optimiste.
- **Ce que l'essai apprend** : pour dépasser 94 %, il faut changer **ce que le réseau voit**, pas combien il en voit. Pistes, par ordre de priorité :
  1. **Ajouter les cases attaquées en entrée** : 64 cases attaquées par le camp au trait et 64 par l'autre camp, calculées avec `is_attacked` de `scripts/chess_rules.py`, soit 781 + 128 = 909 entrées. C'est exactement l'information qui sépare `Check` et `Checkmate`. On n'ajoutera ni « le roi est en échec » ni « nombre de coups légaux » : ce serait donner la réponse au réseau au lieu de la lui faire apprendre.
  2. **Un réseau plus large** (par exemple 1024-512) sur les mêmes données, qui serait plus lent.
- **Suite** : la piste 1 est testée dans l'essai 024, puis avec ces mêmes données dans l'essai 025.

## Essai 024 — Donner au réseau les cases attaquées

### D'où vient l'idée

L'essai 023 a montré deux choses :

1. **Le réseau est à son plafond** : 94,1 % à l'entraînement, 93,7 % en validation. Plus de données ne l'aide plus.
2. **Son erreur principale** : prendre un `Check` pour un `Checkmate` (2 288 cas), parce que pour reconnaître un mat, il faut savoir quelles cases sont attaquées. Avec `flipped-781`, le réseau ne voit que l'emplacement des pièces : il doit reconstruire seul les attaques des fous, tours et dames, et voir qu'une pièce en travers coupe leur ligne.

**Idée** : au lieu de laisser le réseau deviner ces attaques, on les calcule avec les règles du jeu et on les lui donne en entrée. C'est ce que fait un joueur humain : il ne regarde pas seulement où sont les pièces, il voit les cases qu'elles menacent.

- **Hypothèse** : avec les cases attaquées, le réseau sépare mieux `Check` et `Checkmate`, et le score dépasse le plafond de l'essai 023.
- **Autorisé par le sujet** : il interdit les librairies de réseaux de neurones, pas le choix des entrées (« Feel free to design your neural network as you like », à condition de justifier). Le calcul des attaques est notre propre code, sans librairie d'échecs.

### Ce qui a été modifié

| Fichier | Modification |
|---|---|
| `analyzer/attacks.py` (nouveau) | `attacked_squares(squares, by_white)` : toutes les cases attaquées par un camp. On part de chaque pièce et on marque les cases qu'elle menace. Une pièce qui glisse s'arrête à la première pièce rencontrée, qu'elle compte comme attaquée (prise ou défense). On y a aussi déplacé `is_attacked` et les tables de déplacements, qui étaient dans `scripts/chess_rules.py` : l'analyzer en a besoin pour prédire, et `scripts/` n'est pas fait pour lui. |
| `scripts/chess_rules.py` | Importe désormais ces tables et `is_attacked` depuis `analyzer/attacks.py`, au lieu d'en avoir une copie. Le comportement est inchangé : les tests perft passent toujours. |
| `analyzer/encoding.py` | Nouvel encodage `attacks-909`. Les autres encodages ne changent pas : les anciens réseaux se chargent et prédisent comme avant. |
| `tests/test_attacks.py` (nouveau) | 7 tests, détaillés plus bas. |
| `scripts/experiments.py`, `configs/024_attacks_512.conf`, `configs/025_attacks_combined_512.conf` | Les essais 024 et 025. |

### L'encodage `attacks-909`

| Entrées | Signification |
|---|---|
| 0 à 780 | exactement `flipped-781` : la position vue par le camp au trait |
| 781 à 844 | 1 si la case est attaquée par le camp au trait |
| 845 à 908 | 1 si la case est attaquée par l'autre camp |

- Les attaques sont calculées **après** le retournement : « le camp au trait » a toujours les pièces blanches, comme pour les autres entrées.
- **Ce qu'on ne donne pas** : « le roi est en échec », « le roi a une case de fuite », « nombre de coups légaux ». Ce serait donner la réponse, ou presque. Le réseau reçoit seulement ce que chaque pièce menace. C'est à lui de combiner ces informations : où est le roi, si sa case est attaquée, si les cases voisines sont libres et sûres, et si la pièce qui donne l'échec peut être prise ou bloquée.
- **Limite assumée** : pour reconnaître un échec seul, il suffit maintenant de regarder si la case du roi est attaquée. Cette partie devient facile pour le réseau. Le mat reste difficile : les cases attaquées ne disent pas si une pièce est clouée, ni si on peut s'interposer.

### Comment on a vérifié le code

- **Deux calculs indépendants comparés** : `attacked_squares` (en partant des pièces) donne exactement les mêmes cases que 64 appels à `is_attacked` (case par case, la fonction déjà validée par perft). Le test porte sur 300 positions de parties jouées au hasard, pour les deux camps.
- **Cas précis** : position de départ (22 cases attaquées, dont toute la 3e rangée), tour arrêtée par une pièce, sens des pions blancs et noirs, mat du berger vu par les noirs après retournement.
- **Même vue pour les deux couleurs** : une position et sa version aux couleurs inversées donnent les mêmes 909 entrées.
- **De bout en bout** : un réseau `attacks-909` créé, entraîné et utilisé par `./my_torch_analyzer --train` puis `--predict`. Le réseau final actuel (`flipped-781`) prédit toujours. Les 71 tests passent.
- **Vitesse** : lire et encoder les 71 554 positions de la validation prend 6,5 s, contre 1,9 s avec `flipped-781`, soit environ 9 s pour 100 000 positions.

### Le test : un seul changement

On compare avec `021_flipped_reg_512`, qui a **exactement** le même réglage (512-256, ReLU, dropout 0,2, L2 1e-4, Adam 0,001, batch 256, patience 5, seed 42) et **les mêmes données** (jeu officiel, 572 451 positions). Seul l'encodage change. On ne compare pas avec l'essai 022, qui avait 4 fois plus de données : la comparaison ne serait pas équitable.

`scripts/train.py configs/024_attacks_512.conf --name attacks_512 --data data/prepared --reference 021_flipped_reg_512`, sur le second PC. Résultats dans `runs/003_attacks_512/` (numérotation propre à cette machine). Le code n'était pas encore commité : `meta.json` indique le commit `9551203` avec des modifications locales, qui sont celles décrites ici.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `021_flipped_reg_512` | `flipped-781`, 572 451 positions | 92,7 % | 0,921 | 0,96 / 0,89 / 0,92 | 0,009 | 28 / 30 | 1272,9 |
| `024_attacks_512` | `attacks-909`, 572 451 positions | **95,6 %** | **0,949** | **1,00 / 0,92 / 0,93** | −0,004 | 14 / 19 | 156,7 |
| *pour mémoire : `022_combined_512`* | *`flipped-781`, 2 292 472 positions* | *93,9 %* | *0,934* | *0,96 / 0,90 / 0,96* | *0,000* | *16 / 21* | *523,5* |

- 598 019 paramètres, contre 532 483 : les 128 nouvelles entrées ajoutent 128 × 512 poids.
- Durée : 19 epochs en 2 976 s (50 min). Les temps par epoch de 021 et 024 ne se comparent pas : 021 a tourné sur l'autre PC et souffrait du bug des nombres dénormaux (voir « Incidents »).
- Blancs au trait 95,8 %, noirs au trait 95,4 %. Par nombre de pièces : 97,1 % jusqu'à 10, 94,4 % de 11 à 20, 95,8 % au-delà de 20.
- L'écart train-val est négatif parce que l'accuracy d'entraînement est mesurée avec le dropout actif : elle sous-estime un peu le réseau. Ce n'est pas du surapprentissage, et les deux courbes restent collées.

![Courbes de l'essai 024](images/17_attacks.png) ![Confusion de l'essai 024](images/18_confusion_024.png)

### Lecture du résultat

**1. +2,9 points pour un seul changement.** 95,6 % contre 92,7 %. C'est 15 fois la marge d'erreur (±0,2) et l'écart entre seeds (0,17). Avec 4 fois moins de positions, l'essai 024 dépasse aussi le réseau final actuel (93,9 %). **C'est le plus gros gain depuis l'encodage retourné (essai 015).**

**2. Pourquoi ça marche quand plus de données ne marchait pas.** L'essai 023 montrait un plafond : le réseau n'arrivait pas à mieux apprendre ses propres exemples. Ici, le coût d'entraînement descend à 0,114, contre 0,166 dans l'essai 023 : le réseau apprend mieux ses exemples, parce qu'on lui a donné l'information qui lui manquait. Le plafond venait de **ce qu'il voyait**, pas de la quantité d'exemples.

**3. Ce qui s'améliore, classe par classe.**

| Erreur sur la validation | Essai 023 | Essai 024 |
|---|---:|---:|
| `Nothing` pris pour un échec ou un mat | 1 112 | **98** |
| `Check` pris pour un `Nothing` | 544 | **68** |
| `Check` pris pour un `Checkmate` | 2 288 | **1 802** |
| `Checkmate` pris pour un `Check` | 555 | 1 173 |

- **Échec ou rien** : presque résolu. Il suffit maintenant de voir si la case du roi est attaquée.
- **Échec ou mat** : c'est toujours la confusion principale (2 975 erreurs au total). Ce que les cases attaquées ne montrent pas : une pièce clouée qui ne peut pas bouger, une pièce qui peut s'interposer, une prise du roi sur une pièce défendue. Le réseau doit encore le deviner.
- Comparé à l'essai 023 (qui avait 6 fois plus de données), le réseau dit moins souvent « mat » à tort, mais rate un peu plus de vrais mats (rappel 0,93 contre 0,97). Par rapport à 021, qui a les mêmes données, les deux rappels progressent (0,89 → 0,92 et 0,92 → 0,93).

### Conclusion et décision

- **Hypothèse confirmée** : les cases attaquées font passer le même réseau, sur les mêmes données, de 92,7 % à 95,6 %. **Retenu : encodage `attacks-909`.**
- **On ne remplace pas encore le réseau final** : l'essai 022 a montré que des positions en plus aident ce réglage (+1,2 point avec `flipped-781`). L'essai 025 entraîne donc le même réseau `attacks-909` sur les 3,48 M positions de l'essai 023. On gardera le meilleur des deux sur la validation, puis on le testera **une seule fois** sur le test.
- **Le test n'a pas été utilisé** pour cet essai.
- Le code est développé sur une branche à part (`attacks-encoding`) et ne sera fusionné dans `main` qu'avec le nouveau réseau final.

## Essai 025 — Cases attaquées et 3,48 M positions

### La question

L'essai 024 donne 95,6 % avec le jeu officiel seul (572 451 positions). L'essai 023 avait montré que des positions en plus n'aidaient plus `flipped-781`, parce que ce réseau avait atteint son plafond. **Question : maintenant que le réseau voit les cases attaquées, des positions en plus l'aident-elles de nouveau ?**

- **Hypothèse** : oui. L'essai 024 apprend encore à l'epoch 14, son coût d'entraînement baisse toujours, et la confusion échec / mat demande beaucoup d'exemples variés.
- **Méthode** : un seul changement par rapport à l'essai 024, la quantité de données. Même réglage (`configs/025_attacks_combined_512.conf` : `attacks-909`, 512-256, dropout 0,2, L2 1e-4, Adam 0,001, batch 256, patience 5, seed 42), même validation officielle. Les données sont celles de l'essai 023, `data/combined_v3` : 3 481 512 positions, dont aucune de la validation ni du test officiels. Elles n'ont pas été régénérées.

### L'entraînement

`scripts/train.py configs/025_attacks_combined_512.conf --name attacks_combined --data data/combined_v3 --reference 022_combined_512`, sur le second PC, au commit `1e417b4` de la branche `attacks-encoding`. `meta.json` indique des modifications locales : ce sont seulement les logs `essai024.log` et `essai025.log`, non suivis par git. Le code est celui du commit. Résultats dans `runs/004_attacks_combined/`.

- 18 epochs en 10 685 s (3 h), environ 590 s par epoch. L'arrêt anticipé (patience 5) a gardé l'epoch 13.
- **Deux lancements interrompus** avant celui-ci : la fenêtre du terminal a été fermée, ce qui a coupé l'entraînement, puis un lancement a été arrêté volontairement. Leurs dossiers incomplets ont été supprimés. Le premier avait fait une epoch, identique au lancement final (94,03 %) : avec la même seed, les entraînements sont reproductibles.

| Essai | Réglage | Accuracy val. | Macro F1 | Rappel N / C / M | Écart train-val | Meilleure epoch / faites | s/epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| `022_combined_512` | `flipped-781`, 2 292 472 positions (réseau final actuel) | 93,9 % | 0,934 | 0,96 / 0,90 / 0,96 | 0,000 | 16 / 21 | 523,5 |
| `023_combined_v3` | `flipped-781`, 3 481 512 positions | 93,7 % | 0,932 | 0,96 / 0,89 / 0,97 | 0,004 | 17 / 22 | 497,3 |
| `024_attacks_512` | `attacks-909`, 572 451 positions | 95,6 % | 0,949 | 1,00 / 0,92 / 0,93 | −0,004 | 14 / 19 | 156,7 |
| `025_attacks_combined_512` | `attacks-909`, 3 481 512 positions | **96,1 %** | **0,955** | **1,00 / 0,92 / 0,96** | 0,002 | 13 / 18 | 593,6 |

- Blancs au trait 96,2 %, noirs au trait 96,0 %.
- Par nombre de pièces : 97,8 % jusqu'à 10 pièces, 95,1 % de 11 à 20, 95,6 % au-delà de 20.

![Courbes de l'essai 025](images/19_attacks_combined.png) ![Confusion de l'essai 025](images/20_confusion_025.png)

### Lecture du résultat

**1. +0,5 point par rapport à 024, +2,2 points par rapport au réseau final actuel.** 96,1 % contre 95,6 %, soit plus de deux fois la marge d'erreur (±0,2) et l'écart entre seeds (0,17). L'hypothèse est confirmée : avec les cases attaquées, les données en plus servent de nouveau.

**2. Pourquoi les données aident ici, et pas dans l'essai 023.** On a fait deux fois la même opération (passer à 3,48 M positions), avec deux résultats opposés :

| | Avec `flipped-781` (023) | Avec `attacks-909` (025) |
|---|---|---|
| Gain des 3,48 M positions | aucun (−0,2 point) | +0,5 point |
| Coût d'entraînement final | 0,166 | 0,102 |
| Ce qui limitait | ce que le réseau voyait | la variété des exemples |

Avec `flipped-781`, le réseau ne pouvait pas mieux apprendre, même ses propres exemples. Plus de données ne changeait rien. Avec `attacks-909`, il apprend nettement mieux (coût de 0,102) et des exemples en plus l'aident à généraliser. **Le bon ordre était : d'abord donner la bonne information, ensuite ajouter des données.**

**3. Ce qui s'améliore, classe par classe.**

| Erreur sur la validation | 023 | 024 | 025 |
|---|---:|---:|---:|
| `Nothing` pris pour un échec ou un mat | 1 112 | 98 | **67** |
| `Check` pris pour un `Nothing` | 544 | 68 | **57** |
| `Check` pris pour un `Checkmate` | 2 288 | **1 802** | 2 022 |
| `Checkmate` pris pour un `Check` | 555 | 1 173 | **642** |
| `Checkmate` pris pour un `Nothing` | 29 | 10 | **3** |
| **Total des erreurs** | 4 528 | 3 151 | **2 791** |

- Les mats ratés baissent presque de moitié (1 173 → 642) : le rappel de `Checkmate` remonte à 0,96, comme avec le réseau final actuel, mais sans en perdre ailleurs.
- La principale erreur restante : **2 022 échecs pris pour des mats** (8,1 % des échecs). Le réseau voit les cases attaquées, mais pas les parades plus fines, comme une pièce clouée, une interposition possible ou le roi qui prend une pièce non défendue. Quand il hésite, il penche vers « mat ».
- Les erreurs entre « rien » et « quelque chose » sont devenues rares (127 sur 71 554).

**4. Pas de surapprentissage.** 96,3 % à l'entraînement, 96,1 % en validation. Les courbes restent collées, et la validation oscille d'une epoch à l'autre (95,7 % à 96,1 %) sans tendance à la baisse. L'arrêt anticipé a gardé la meilleure epoch.

### Conclusion et décision

- **Meilleur réseau obtenu : 96,1 % sur la validation**, contre 93,9 % pour le réseau final actuel.
- **Candidat au remplacement du réseau final** : `runs/004_attacks_combined/best.nn`. Prochaine étape : l'évaluer **une seule fois** sur le test officiel (71 554 positions jamais utilisées pour un choix), puis le copier dans `my_torch_network_final.nn` (essai 026).
- **Ce que la série 023-025 apprend** : quand un réseau plafonne avec un écart train-val nul, il ne faut pas lui donner plus d'exemples, mais de meilleures entrées. Une fois ces entrées données, les exemples en plus redeviennent utiles.

## Essai 026 — Nouveau réseau final

### Le choix

On garde `runs/004_attacks_combined/best.nn` (essai 025, epoch 13). C'est le meilleur sur la validation (96,1 %, contre 95,6 % pour 024 et 93,9 % pour l'ancien réseau final). Le choix a été fait **avant** de regarder le test, seulement d'après la validation.

### Le test, une seule fois

`scripts/evaluate.py runs/004_attacks_combined/best.nn data/prepared/test.txt --json runs/004_attacks_combined/test_scores.json`. Le test contient les 71 554 positions officielles mises de côté dès le début. Elles n'ont jamais servi à entraîner, à arrêter un entraînement ou à choisir un réseau. L'empreinte du réseau testé est dans `runs/004_attacks_combined/test_used_once.txt`.

| Sur le test (71 554 positions) | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Nothing | 0,998 | 0,997 | 0,998 |
| Check | 0,972 | 0,911 | 0,940 |
| Checkmate | 0,882 | 0,964 | 0,921 |

- **Accuracy 95,94 %, macro F1 0,953**, contre 93,76 % et 0,933 pour l'ancien réseau final (essai 020) : **+2,2 points**.
- Validation 96,1 %, test 95,9 % : les deux scores sont proches. Le choix d'après la validation n'a presque pas gonflé le score, et le réseau généralise bien.
- Blancs au trait 96,1 %, noirs au trait 95,9 %. Jusqu'à 10 pièces 97,8 %, de 11 à 20 pièces 95,1 %, au-delà de 20 pièces 95,0 %.
- Principale erreur : 2 170 `Check` pris pour des `Checkmate` (8,7 % des échecs), puis 601 `Checkmate` pris pour des `Check`. Les autres erreurs sont rares (135 en tout).

![Confusion du réseau final](images/21_confusion_final_026.png)

### Remplacement et vérifications

- `runs/004_attacks_combined/best.nn` copié sans réentraînement dans `my_torch_network_final.nn` (2,9 Mo). Les deux fichiers ont la même empreinte SHA-256 (`f9e7fb92886a0eeb…`).
- **Avec le vrai programme** : `./my_torch_analyzer --predict my_torch_network_final.nn data/prepared/test.txt` donne la réponse complète avec la couleur (`Check Black`…). Elle est identique à la réponse attendue pour 68 651 lignes sur 71 554, soit 95,94 %, comme `evaluate.py`. La règle de la couleur ne fait perdre aucun point.
- `evaluate.py` sur la validation avec le fichier final : 96,10 %, comme pendant l'entraînement.
- Prédiction de 100 000 lignes : 6,8 s.
- L'ancien réseau final reste disponible dans l'historique git (commit `7d081ef`). Ses fichiers `runs/022_combined_512/` et `runs/020_final/` sont sur l'autre PC.

## Incidents et essais ratés

- **Lenteur due aux nombres dénormaux.** Avec L2, des poids inutilisés deviennent infimes. Le temps par epoch de `021_flipped_reg_512` est passé de 150 s à 2 100 s, et la 3e epoch de 022 a duré 71 minutes. Mesure : produits de matrices environ 12 fois plus lents sur ces poids (55 s contre 4,6 s). **Correctif** : les optimiseurs remettent à 0 les valeurs sous 1e-100, toutes les 100 mises à jour. 022 a été arrêté puis relancé : ses epochs sont restées à environ 525 s. Ses scores aux epochs 1 à 3 sont identiques avant et après le correctif. Log d'origine : `runs/phase2_022_avant_correctif.err`.
- **Test lancé avec le mauvais encodage.** `scripts/evaluate.py` a lu `test.npz`, encodé en `onehot-781`, pour un réseau `flipped-781` : **65,2 %**, avec 94 % quand les blancs jouent et 41 % quand les noirs jouent (pour les blancs, les deux encodages coïncident). Ce score n'a aucune valeur. **Correctif** : l'outil prend l'encodage du réseau et refuse un `.npz` qui ne convient pas. Le correctif a été vérifié sur la validation (93,85 %, comme le vrai programme) avant de relancer le test. Le résultat erroné est gardé : `runs/020_final/test_scores_MAUVAIS_ENCODAGE.json`.
- **Doublons.** 7 460 doublons trouvés dans le jeu officiel, contre environ 3 180 attendus au départ. Aucune contradiction d'étiquette.
- **La moulinette évaluait l'ancien réseau de référence.** Après l'essai 026, la moulinette donnait exactement le même résultat qu'avec l'ancien réseau : 8 tests sur 10, avec les deux « High accuracy » des niveaux Full et Full + color en échec. Cause probable : le dépôt contenait deux fichiers dont le nom commence par `my_torch_network` (`my_torch_network_baseline.nn` et `my_torch_network_final.nn`). Le sujet impose seulement ce début de nom, et `baseline` passe avant `final` par ordre alphabétique. **Correctif** : l'ancien réseau de référence a été déplacé dans `docs/networks/baseline_essai001.nn`, et il ne reste qu'un seul `my_torch_network_final.nn`. Moulinette suivante : **10 sur 10**, tous les niveaux « High accuracy » validés. Règle retenue : un seul fichier `my_torch_network*` à la racine.
- **numpy sur 16 threads ralentissait l'entraînement.** La mesure du calcul parallèle (`scripts/bench_parallel.py`, [BONUS.md](BONUS.md#calcul-parallèle)) montre qu'une epoch va 4 fois plus vite avec 4 threads (6,0 s pour 100 000 positions) qu'avec les 16 threads que numpy prend par défaut (23,8 s). Nos matrices sont trop petites pour tant de threads. Les essais 023 à 025 ont tourné avec ce défaut ; leurs scores ne changent pas, seulement leur durée. L'effet sur l'autre PC (12 threads), où ont tourné les essais précédents, n'a pas été mesuré. **Correctif** : `my_torch` fixe 4 threads par défaut, sauf si l'environnement en demande un autre nombre.

## Historique : premiers essais sur Lichess

Avant de disposer du jeu officiel, les essais utilisaient seulement des positions Lichess, avec des classes équilibrées : les scores **ne sont pas comparables** à ceux ci-dessus. Détail : `runs/lichess/`.

| Essai | Accuracy | Macro F1 | Temps |
|---|---:|---:|---:|
| `01_reference` | 73,0 % | 0,730 | 701 s |
| `02_no_hidden_layer` | 60,9 % | 0,605 | 31 s |
| `03_small_network` | 72,8 % | 0,728 | 144 s |
| `04_deep_network` | 73,3 % | 0,734 | 1816 s |
| `05_tanh` | 73,2 % | 0,733 | 862 s |
| `06_init_xavier` | 72,7 % | 0,729 | 686 s |
| `07_sgd_momentum` | 71,1 % | 0,709 | 521 s |
| `08_lr_high` | 72,6 % | 0,729 | 688 s |
| `09_batch_32` | 73,8 % | 0,739 | 1924 s |
| `10_dropout` | 73,8 % | 0,740 | 728 s |
| `11_weight_decay` | 72,9 % | 0,731 | 642 s |
| `12_data_25k` | 65,1 % | 0,651 | 218 s |
| `13_data_400k` | 81,6 % | 0,816 | 1585 s |

La quantité de données dominait déjà (`12_data_25k`, `01_reference`, `13_data_400k`). `final_512` a été interrompu après 1 epoch.
