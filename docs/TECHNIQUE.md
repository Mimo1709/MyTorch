# my_torch

Bibliothèque de réseaux de neurones écrite à la main en Python (numpy uniquement), et analyseur d'échecs qui prédit l'état d'une partie à partir d'une position FEN : `Nothing`, `Check White`, `Check Black`, `Checkmate White` ou `Checkmate Black`.

**Réseau fourni : `my_torch_network_final.nn`. Sur le jeu de test officiel (71 554 positions jamais vues) : 95,94 % d'accuracy, macro F1 0,953.** (Ancien réseau final : 93,76 %.)

## Documentation

| Document | Contenu |
|---|---|
| Ce README | Installation, utilisation, formats, résultats |
| [docs/ARCHITECTURE.md](ARCHITECTURE.md) | Organisation du code, utilisation du module `my_torch` en Python, fichier de sauvegarde, tests |
| [docs/DECISIONS.md](DECISIONS.md) | Les 12 grandes décisions : alternatives, justification, impact mesuré |
| [docs/HYPERPARAMETERS.md](HYPERPARAMETERS.md) | Chaque hyperparamètre du réseau final : valeur, raison, essai qui le prouve |
| [docs/EXPERIMENTS.md](EXPERIMENTS.md) | Le journal des 26 essais, réussis ou ratés, avec leurs graphiques |
| [docs/BONUS.md](BONUS.md) | Calcul parallèle mesuré, courbes comparées, métriques, recherche d'hyperparamètres |

## Installation

Il faut Python 3 et numpy. matplotlib ne sert qu'aux graphiques.

```
pip install -r requirements.txt
make
```

`make clean` et `make fclean` ne suppriment ni les scripts ni le réseau rendu. `make tests_run` lance les tests.

numpy calcule sur 4 threads par défaut, le meilleur réglage mesuré (voir [docs/BONUS.md](BONUS.md#calcul-parallèle)). Pour changer : `OPENBLAS_NUM_THREADS=8 ./my_torch_analyzer ...`.

## Utilisation

### Analyseur

```
./my_torch_analyzer --predict LOADFILE CHESSFILE
./my_torch_analyzer --train [--save SAVEFILE] [--history CSVFILE] LOADFILE CHESSFILE
```

| Argument | Rôle |
|---|---|
| `--predict` | Écrit une prédiction par ligne de `CHESSFILE` sur la sortie standard. L'étiquette attendue, si elle est présente, est ignorée. |
| `--train` | Entraîne le réseau. Chaque ligne doit contenir une FEN et l'étiquette attendue. |
| `--save` | Fichier de sortie. Sans cette option, `LOADFILE` est remplacé. |
| `--history` | Écrit les scores de chaque epoch dans un CSV. |

```
$ ./my_torch_analyzer --predict my_torch_network_final.nn positions.txt
Nothing
Check White
Checkmate Black
```

En cas d'erreur, le programme écrit un message sur la sortie d'erreur et quitte avec le code 84.

En mode `--train`, 10 % des échiquiers sont gardés pour la validation s'il y en a au moins 20. La progression s'affiche sur la sortie d'erreur.

### Générateur

```
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]
./my_torch_generator configs/baseline.conf 3    # baseline_1.nn, baseline_2.nn, baseline_3.nn
```

Chaque réseau a sa propre seed (seed de base + indice), donc des poids différents.

## Format des `.conf`

Un fichier JSON :

```json
{
  "seed": 42,
  "network": {
    "input_size": 781,
    "init": "he",
    "layers": [
      {"size": 512, "activation": "relu", "dropout": 0.2},
      {"size": 256, "activation": "relu", "dropout": 0.2},
      {"size": 3, "activation": "softmax"}
    ]
  },
  "training": {
    "loss": "cross_entropy",
    "optimizer": {"name": "adam", "learning_rate": 0.001},
    "batch_size": 256,
    "epochs": 30,
    "shuffle": true,
    "patience": 5,
    "l2": 0.0001
  },
  "metadata": {"encoding": "flipped-781"}
}
```

| Champ | Valeurs | Défaut |
|---|---|---|
| `seed` | entier | aléatoire |
| `network.input_size` | entier : 781 pour `onehot-781` et `flipped-781`, 769 pour `no-castling-769`, 909 pour `attacks-909` | obligatoire |
| `network.init` | `he`, `xavier`, `lecun`, `naive` | `he` |
| `layers[].size` | entier : 3 en sortie | obligatoire |
| `layers[].activation` | `linear`, `relu`, `sigmoid`, `tanh`, `softmax` | `relu` |
| `layers[].init` | comme `network.init`, pour une seule couche | `network.init` |
| `layers[].dropout` | part des neurones coupés à l'entraînement | 0 |
| `training.loss` | `cross_entropy`, `mse` | `cross_entropy` |
| `training.optimizer` | `{"name": "adam", "learning_rate": ...}` ou `{"name": "sgd", "learning_rate": ..., "momentum": ...}` | Adam, 0,001 |
| `training.batch_size` | entier | 32 |
| `training.epochs` | entier | 10 |
| `training.shuffle` | booléen | `true` |
| `training.l2` | pénalité sur la taille des poids | 0 |
| `training.lr_schedule` | `{"type": "exponential", "factor": 0.95}` ou `{"type": "step", "factor": 0.5, "every": 5}` | aucun |
| `training.class_weights` | `"balanced"` ou une liste | aucun |
| `training.patience` | epochs sans progrès avant l'arrêt | aucune |
| `training.min_delta` | progrès minimal du coût de validation | 0,0001 |
| `training.validation_split` | part gardée pour la validation si aucune n'est fournie | 0 |
| `metadata.encoding` | `onehot-781`, `flipped-781`, `no-castling-769`, `attacks-909` | `onehot-781` |

Une clé inconnue dans `training` est refusée, pour qu'une faute de frappe ne passe pas inaperçue.

## Format des `.nn`

Une archive numpy (`.npz`) lue sans `pickle`, donc sans exécution de code à l'ouverture. Elle contient :

- `description` : un JSON avec la version du format, la seed, la taille d'entrée, les couches, les réglages d'entraînement et l'encodage ;
- `weights_i` et `biases_i` : les poids et les biais de chaque couche.

L'état de l'optimiseur (moments d'Adam) n'est pas sauvé : chaque `--train` repart de zéro sur ce point.

Le réseau se suffit donc à lui-même : il peut prédire et reprendre un entraînement avec le bon encodage, sans fichier de configuration. L'écriture passe par un fichier temporaire : une interruption ne peut pas abîmer un réseau existant.

## Architecture du code

| Dossier | Contenu |
|---|---|
| `my_torch/` | Le module générique, sans rien sur les échecs : couches, activations, coûts, optimiseurs, initialisations, réseau, métriques, générateur |
| `analyzer/` | Les échecs : lecture des FEN, cases attaquées, encodage, étiquettes, chargement, ligne de commande |
| `scripts/` | Préparation des données, entraînement, évaluation, expériences, recherche, mesure du parallélisme, graphiques |
| `configs/` | Un `.conf` par essai du journal |
| `tests/` | Tests unitaires : gradient numérique, XOR, morpion, règles d'échecs, cases attaquées, FEN, CLI |
| `docs/` | Documentation, journal d'expériences, graphiques, ancien réseau de référence (`docs/networks/`) |

Le détail de chaque fichier est dans [docs/ARCHITECTURE.md](ARCHITECTURE.md).

Le module reste générique : les tests l'entraînent aussi sur XOR et sur le morpion (`tests/test_xor.py`, `tests/test_tictactoe.py`).

## Encodage des échiquiers

Le réseau reçoit 781 valeurs, 0 ou 1 :

| Entrées | Signification | Pourquoi |
|---|---|---|
| 0 à 767 | une entrée par couple (type de pièce, case) | sans ordre artificiel entre les pièces |
| 768 | camp au trait | seul le roi du camp au trait peut être en échec |
| 769 à 772 | droits de roque | partie de la position |
| 773 à 780 | colonne de la prise en passant | une prise en passant peut être la seule parade à un mat |

Les compteurs de coups ne sont pas utilisés : ils n'influencent ni l'échec ni le mat.

`flipped-781` voit la position toujours du point de vue du camp au trait. Les deux couleurs ne font plus qu'un seul problème, ce qui fait gagner 5 points (essais 015 et 021). Le réseau final utilise `attacks-909`, qui ajoute à `flipped-781` les cases attaquées.

### `attacks-909` : les cases attaquées en plus

| Entrées | Signification | Pourquoi |
|---|---|---|
| 0 à 780 | `flipped-781` | la position vue par le camp au trait |
| 781 à 844 | case attaquée par le camp au trait | savoir si la pièce qui donne l'échec peut être prise |
| 845 à 908 | case attaquée par l'autre camp | savoir si le roi est attaqué et s'il a une case où fuir |

Les attaques sont calculées par notre propre code (`analyzer/attacks.py`, sans librairie d'échecs). Une pièce qui glisse s'arrête à la première pièce rencontrée. Le réseau ne reçoit ni « en échec » ni « nombre de coups légaux » : c'est à lui de combiner les menaces pour trouver l'échec et le mat.

À réglage et données identiques, cet encodage fait passer la validation de 92,7 % à **95,6 %** (essai 024). Il est environ 3 fois plus lent à calculer que `flipped-781`, mais la prédiction de 100 000 lignes reste sous 10 s.

## 3 classes et une règle pour la couleur

Le réseau prédit `Nothing`, `Check` ou `Checkmate`. La couleur vient ensuite du trait : c'est le camp qui ne joue pas qui donne l'échec ou le mat.

Cette règle est vraie pour les 423 019 lignes officielles qui portent une couleur, sans exception, et le format final obtient exactement le même score que les 3 classes. Elle est exacte par construction, donc le réseau n'a pas à l'apprendre.

Un réseau à 5 sorties n'a pas fait moins bien sur l'échantillon (63,2 % contre 61,3 %, à la limite de la marge d'erreur) : ce choix repose sur l'argument ci-dessus, pas sur cet essai (voir l'essai 016).

## Préparation des données

`scripts/prepare_data.py`, à partir du jeu officiel (723 019 lignes) :

1. **Doublons** : 7 460 lignes retirées, 715 559 gardées. Sans cela, une même position pourrait se trouver à la fois à l'entraînement et au test. Aucune contradiction d'étiquette.
2. **Séparation stratifiée** 80 / 10 / 10 avec la seed 42 : 572 451 positions d'entraînement, 71 554 de validation, 71 554 de test.
3. **Traçabilité** : `split_info.json` donne les tailles et la répartition des classes.

Le réseau final ajoute à l'entraînement 2 909 061 positions (3 481 512 au total) tirées de parties Lichess de janvier à juin 2013 (domaine public), de parties jouées au hasard et de positions tirées au hasard. Elles sont étiquetées par nos propres règles (`scripts/chess_rules.py`), validées sur des valeurs perft publiées, et un contrôle indépendant avec python-chess n'a trouvé aucune erreur sur les échantillons vérifiés. `scripts/merge_data.py` écarte toute position présente dans la validation ou le test officiels : le score reste mesuré uniquement sur des données fournies et jamais vues.

## Reproduire le réseau final

Depuis la racine du dépôt, avec le jeu officiel décompressé dans `data/raw/{nothing,check,checkmate}/` :

```
python3 scripts/prepare_data.py

# Parties de janvier à juin 2013 : https://database.lichess.org/ (décompressées, puis concaténées)
cat data/raw/lichess/lichess_db_standard_rated_2013-0[1-6].pgn > data/raw/lichess_2013_h1.pgn
python3 scripts/generate_dataset.py --pgn data/raw/lichess_2013_h1.pgn --random-games 6000 \
    --random-boards 200000 --per-class 1500000 --out data/v3 --jobs 14
python3 scripts/merge_data.py --extra data/v3/train.txt --out data/combined_v3

python3 scripts/train.py configs/025_attacks_combined_512.conf --name attacks_combined --data data/combined_v3
cp runs/<numéro>_attacks_combined/best.nn my_torch_network_final.nn
python3 scripts/evaluate.py my_torch_network_final.nn data/prepared/test.txt
```

Réglage : `configs/025_attacks_combined_512.conf`. La génération des positions prend environ 1 à 2 heures, et l'entraînement environ 3 heures sur 16 threads (18 epochs de 590 s). Le jeu d'entraînement encodé occupe environ 3,2 Go de mémoire vive (3,48 M × 909 octets).

Ancien réseau final (essai 022, 93,76 % sur le test) : `configs/022_combined_512.conf`, sur les positions Lichess de janvier à mars 2013 (`--random-games 3000 --random-boards 100000 --per-class 800000 --out data/v2`, puis `merge_data.py` par défaut).

Pour lancer un essai du journal ou les graphiques :

```
python3 scripts/experiments.py --list
python3 scripts/experiments.py --data data/prepared_50000 --jobs 4 002 003
python3 scripts/figures.py
```

## Benchmarks

Le détail de chaque essai, y compris les ratés, est dans [docs/EXPERIMENTS.md](EXPERIMENTS.md).

![Progression](images/14_progression.png)

**Comment on est arrivé là :**

1. La référence (`781 → 256 → 128 → 3`) apprend par cœur : 100 % à l'entraînement, 61 % en validation sur 40 000 positions.
2. Sur cet échantillon, seul l'encodage retourné apporte un gain net (+4,9 points). Sur si peu de positions, les autres réglages restent dans la marge d'erreur ou dégradent le score.
3. La quantité de données domine : chaque doublement du jeu fait gagner 6 à 7 points, et la courbe ne plafonne pas.
4. Sur le jeu complet, l'encodage retourné, un réseau plus large et les protections contre le surapprentissage mènent à 92,7 %.
5. Les positions Lichess ajoutent 1,2 point.
6. 52 % de positions en plus n'apportent plus rien (93,7 %, essai 023). Le réseau fait aussi peu d'erreurs sur ses positions d'entraînement que sur la validation : il a atteint son plafond. C'est ce qu'il voit qu'il faut changer, pas combien il en voit.
7. On lui donne en plus les cases attaquées par chaque camp (`attacks-909`) : **95,6 %** avec le jeu officiel seul (essai 024), contre 92,7 % pour le même réglage avec l'ancien encodage. Les erreurs entre « rien » et « échec » ont presque disparu ; la confusion qui reste est entre échec et mat.
8. Avec les cases attaquées, les 3,48 M positions de l'essai 023 aident de nouveau : **96,1 %** (essai 025). Le bon ordre était d'abord la bonne information, ensuite plus de données.
9. Ce réseau devient le réseau final : **95,94 % sur le test**, contre 93,76 % pour l'ancien (essai 026).

| Essai | Entraînement | Réglage | Accuracy (validation officielle) | Macro F1 |
|---|---:|---|---:|---:|
| `017_size_100pct` | 572 451 | référence | 82,6 % | 0,822 |
| `021_flipped` | 572 451 | encodage retourné, patience 5 | 88,0 % | 0,874 |
| `021_flipped_reg_512` | 572 451 | + 512-256, dropout 0,2, L2 1e-4 | 92,7 % | 0,921 |
| **`022_combined_512`** | 2 292 472 | + positions Lichess | **93,9 %** | **0,934** |
| `023_combined_v3` (non retenu) | 3 481 512 | + 52 % de positions | 93,7 % | 0,932 |
| `024_attacks_512` | 572 451 | réglage de `021_flipped_reg_512` + cases attaquées (`attacks-909`) | 95,6 % | 0,949 |
| `025_attacks_combined_512` | 3 481 512 | `024_attacks_512` + positions de l'essai 023 | **96,1 %** | **0,955** |

![Taille du dataset](images/11_dataset_size.png)

**Anti-overfitting** : sans protection, le coût de validation grimpe pendant que l'entraînement atteint 100 %. Le réseau final combine arrêt anticipé, dropout, L2 et davantage de données : l'écart d'accuracy entre entraînement et validation reste négligeable (0,002 pour l'essai 025).

![Surapprentissage](images/08_overfitting.png)
![Protections](images/08_protections.png)

### Score final sur le test

Le réseau (essai 025) a été figé d'après la validation avant d'être évalué une seule fois sur le test (essai 026).

| Classe | Précision | Rappel | F1 | Positions |
|---|---:|---:|---:|---:|
| Nothing | 0,998 | 0,997 | 0,998 | 29 756 |
| Check | 0,972 | 0,911 | 0,940 | 24 813 |
| Checkmate | 0,882 | 0,964 | 0,921 | 16 985 |
| **Ensemble** | | | **accuracy 95,94 %, macro F1 0,953** | **71 554** |

Blancs au trait 96,1 %, noirs au trait 95,9 %. Jusqu'à 10 pièces 97,8 %, de 11 à 20 pièces 95,1 %, au-delà de 20 pièces 95,0 %.

![Confusion](images/21_confusion_final_026.png)

Ancien réseau final (essai 020), sur le même test : 93,76 %, macro F1 0,933.

![Confusion de l'ancien réseau](images/09_confusion_final.png)

**Stabilité** : avec 4 seeds, le réglage de `021_flipped_reg_512` donne 92,79 % ± 0,17 (essai 019). Elle n'a pas été remesurée pour `attacks-909`.

**Temps de prédiction pour 100 000 lignes** : 6,8 s pour le réseau final (WSL Ubuntu, 16 threads, numpy avec OpenBLAS). L'essentiel de ce temps sert à lire les FEN et à calculer les cases attaquées ; le calcul du réseau lui-même est rapide. Fichier du réseau : 2,9 Mo. Avec l'ancien réseau (i5-1235U) : 8 s avec OpenBLAS, 37 s avec un numpy sans bibliothèque de calcul optimisée.

## Limites connues

- **Échec et mat** : la confusion la plus fréquente est un `Check` pris pour un `Checkmate` (2 170 cas sur le test, 8,7 % des échecs). Les cases attaquées ne montrent pas toutes les parades (pièce clouée, interposition), et le réseau penche vers « mat » quand il hésite.
- **Pas de garantie de légalité** : le réseau estime, il ne calcule pas. Les pat sont comptés comme `Nothing`.
- **Phase 1 sur échantillon** : la plupart des réglages n'ont été comparés que sur 40 000 positions, où la marge d'erreur est de ±1,4 point. Ces classements peuvent changer sur le jeu complet.
- **Validation** : elle a servi à l'arrêt anticipé et au choix du réseau, donc son score peut être légèrement optimiste. Seul le score du test est sans biais de sélection.
- **Stabilité mesurée sur le jeu officiel seul** : voir l'essai 019.

## Pistes d'amélioration

- Vérifier `tanh` sur le jeu complet : il a gagné 3 points sur l'échantillon, sans confirmation.
- Pour la confusion échec / mat qui reste : d'autres menaces calculées, comme les pièces clouées, ou un réseau plus large.
- Mesurer la stabilité (plusieurs seeds) du réglage final.
- Avec `flipped-781`, ajouter des positions n'aidait plus (essai 023). Avec `attacks-909`, ça aide de nouveau (essai 025) : plus de positions pourrait encore faire gagner un peu.
