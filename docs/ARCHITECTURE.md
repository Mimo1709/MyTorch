# Architecture et module `my_torch`

Ce document décrit comment le code est organisé, comment utiliser le module `my_torch` depuis Python, et comment un réseau est sauvegardé. Les choix sont justifiés dans [DECISIONS.md](DECISIONS.md), les hyperparamètres dans [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

## Vue d'ensemble

Le projet est coupé en deux parties qui ne se mélangent pas :

| Partie | Dossier | Connaît les échecs ? | Rôle |
|---|---|---|---|
| **Module réseau** | `my_torch/` | non | Créer, entraîner, sauvegarder et charger n'importe quel réseau dense |
| **Analyseur d'échecs** | `analyzer/` | oui | Lire les FEN, les transformer en nombres, appeler le module, écrire les réponses |
| Outils | `scripts/` | oui | Préparer les données, lancer les essais, mesurer, dessiner les graphiques |

Le sens des dépendances est unique : `analyzer/` et `scripts/` importent `my_torch/`, jamais l'inverse. La preuve que le module est générique : les tests l'entraînent aussi sur XOR (`tests/test_xor.py`) et sur le morpion (`tests/test_tictactoe.py`), deux problèmes sans aucun rapport avec les échecs.

```
                   my_torch_generator            my_torch_analyzer
                          │                             │
                          ▼                             ▼
  configs/*.conf ──► my_torch/generator.py     analyzer/cli.py
                          │                    │        │
                          ▼                    ▼        ▼
                  ┌──────────────────┐   analyzer/dataset.py ──► analyzer/fen.py
                  │ my_torch/        │         │                  (FEN → Position)
                  │  network.py  ◄───┼─────────┤
                  │  layers.py       │         ▼
                  │  activations.py  │   analyzer/encoding.py ──► analyzer/attacks.py
                  │  losses.py       │   (Position → 909 nombres)  (cases attaquées)
                  │  optimizers.py   │         │
                  │  initializers.py │         ▼
                  │  metrics.py      │   analyzer/labels.py
                  └──────────────────┘   (classe → « Check White »)
```

## Le module `my_torch/`

| Fichier | Contenu |
|---|---|
| `network.py` | `Network` : création depuis une config, passe avant, rétropropagation, entraînement en mini-batch, arrêt anticipé, prédiction, évaluation, sauvegarde et chargement |
| `layers.py` | `Dense` : couche entièrement connectée `z = x·W + b`, puis `a = f(z)`, avec dropout optionnel |
| `activations.py` | `linear`, `relu`, `sigmoid`, `tanh`, `softmax`, avec leurs dérivées |
| `losses.py` | `cross_entropy` et `mse` (erreur quadratique moyenne), avec leurs gradients |
| `optimizers.py` | `sgd` (avec momentum optionnel) et `adam` |
| `initializers.py` | `he`, `xavier`, `lecun`, `naive` (le dernier sert seulement de point de comparaison) |
| `metrics.py` | Matrice de confusion, précision, rappel, F1 par classe |
| `generator.py` | Le programme `my_torch_generator` : crée des réseaux vierges à partir de fichiers de config |
| `errors.py` | `MyTorchError` : toute erreur du module, transformée en message + code 84 par les programmes |

Seul numpy est utilisé, pour les calculs sur les tableaux. Aucune librairie de réseaux de neurones.

### Ce que fait l'entraînement, étape par étape

`Network.train(X, y, X_val, y_val)` répète, pour chaque epoch :

1. **Mélange** des exemples (`shuffle`), avec le générateur aléatoire du réseau : même seed, même ordre.
2. **Pour chaque mini-batch** de `batch_size` exemples :
   1. *passe avant* : chaque couche calcule `x·W + b` puis l'activation. Pendant l'entraînement, le dropout éteint au hasard une part des neurones ;
   2. *coût* : cross-entropy entre la sortie softmax et la bonne réponse ;
   3. *rétropropagation* : chaque couche reçoit l'erreur de la couche suivante, calcule le gradient de ses poids et renvoie l'erreur à la couche précédente. Pour softmax + cross-entropy, le gradient se simplifie en `sortie − cible` ;
   4. *L2* : on ajoute `l2 × W` au gradient des poids, ce qui pousse les poids vers 0 ;
   5. *mise à jour* : l'optimiseur (Adam) modifie les poids et les biais.
3. **Validation** : coût et accuracy sur les données de validation, sans dropout.
4. **Arrêt anticipé** : si le coût de validation n'a pas baissé d'au moins `min_delta` depuis `patience` epochs, on s'arrête et on **remet les poids de la meilleure epoch**.

La rétropropagation est vérifiée par un **gradient numérique** (`tests/test_gradient.py`) : on bouge chaque poids d'un tout petit peu, on regarde comment le coût change, et on compare avec le gradient calculé. Les deux concordent pour ReLU, softmax + cross-entropy, MSE et la sortie binaire.

### Utiliser le module depuis Python

```python
import numpy as np
from my_torch.network import Network

# 1. Créer un réseau vierge à partir d'une configuration (même format que les .conf)
config = {
    "seed": 42,
    "network": {"input_size": 2, "init": "he",
                "layers": [{"size": 8, "activation": "tanh"},
                           {"size": 2, "activation": "softmax"}]},
    "training": {"optimizer": {"name": "adam", "learning_rate": 0.01},
                 "batch_size": 4, "epochs": 500},
}
network = Network.from_config(config)

# 2. Entraîner : X a la forme (exemples, entrées), y contient l'indice de la bonne classe
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])                       # XOR
history = network.train(X, y)                     # historique par epoch : loss, accuracy...

# 3. Prédire et évaluer
print(network.predict(X))                         # [0 1 1 0]
print(network.predict_proba(X))                   # probabilité de chaque classe
print(network.evaluate(X, y))                     # {'loss': ..., 'accuracy': 1.0}

# 4. Sauvegarder puis recharger
network.save("xor.nn")
same = Network.load("xor.nn")
```

Autres possibilités :

- `network.train(X, y, X_val, y_val, on_epoch=fonction)` : validation fournie à part, et une fonction appelée à chaque epoch (affichage, CSV…).
- `"validation_split": 0.1` dans `training` : le réseau garde lui-même 10 % des données pour la validation.
- `network.compute_gradients(X, y)` : une passe avant et une rétropropagation seules, sans mise à jour (utilisé par le test du gradient numérique).
- `my_torch.metrics.confusion_matrix(y_vrai, y_prédit, n_classes)` et `per_class_scores(matrice)`.

Toutes les options de `training` sont listées dans le [README](../README.md#format-des-conf). Une clé inconnue est refusée : une faute de frappe ne passe pas inaperçue.

### Créer des réseaux en ligne de commande

```
./my_torch_generator configs/025_attacks_combined_512.conf 3
```

Cette commande crée `025_attacks_combined_512_1.nn`, `_2.nn` et `_3.nn`. Chaque réseau reçoit la seed de la config + son numéro : les poids de départ sont différents, mais toujours les mêmes d'une exécution à l'autre. C'est la méthode proposée par le sujet. Elle sert à comparer plusieurs départs aléatoires d'une même architecture.

## Le fichier de sauvegarde `.nn`

### Ce qu'il contient

Une archive numpy compressée (`.npz`) avec :

| Entrée | Contenu | Pourquoi c'est nécessaire |
|---|---|---|
| `description` | JSON : version du format, seed, taille d'entrée, pour chaque couche (taille, activation, init, dropout), réglages d'entraînement, `metadata` (encodage, classes) | Reconstruire exactement le même réseau, savoir comment encoder les positions, pouvoir reprendre un `--train` sans le `.conf` |
| `weights_0`, `biases_0`, … | Les poids et biais de chaque couche, en float64 | Ce que le réseau a appris |

Le réseau final pèse 2,9 Mo pour 598 019 paramètres.

### Ce qu'il ne contient pas, volontairement

- **Les moments d'Adam** : ils ne servent qu'à continuer un entraînement en cours. Un `--train` repart d'un optimiseur neuf. Ça doublerait la taille du fichier pour un usage que nous n'avons pas.
- **Les données d'entraînement** : trop lourdes, et inutiles pour prédire.

### Les protections

- **Pas de `pickle`** : le fichier est lu avec `allow_pickle=False`. Un `.nn` piégé ne peut pas exécuter de code à l'ouverture.
- **Vérifications au chargement** : version du format, formes des matrices, valeurs finies (pas de NaN). Un fichier abîmé ou tronqué donne un message clair et le code 84.
- **Écriture sûre** : on écrit d'abord dans `fichier.nn.tmp`, puis on le renomme. Une coupure pendant la sauvegarde ne détruit pas le réseau existant.
- **Le réseau sait comment lire ses entrées** : `metadata.encoding` indique l'encodage (`attacks-909` pour le réseau final). L'analyseur refuse un réseau dont la taille d'entrée ne correspond pas.

Les alternatives au format (pickle, JSON seul, binaire maison) sont comparées dans [DECISIONS.md](DECISIONS.md#d8-format-de-sauvegarde-nn).

## L'analyseur `analyzer/`

| Fichier | Rôle |
|---|---|
| `cli.py` | Lecture des arguments, modes `--predict` et `--train`, erreurs → code 84 |
| `fen.py` | Lecture et validation d'une FEN : placement, trait, roques, prise en passant, compteurs |
| `encoding.py` | Transforme une position en vecteur de 0 et de 1 : `onehot-781`, `flipped-781`, `no-castling-769`, `attacks-909` |
| `attacks.py` | Les cases attaquées par chaque camp (utilisé par `attacks-909` et par les règles d'échecs) |
| `labels.py` | Lit les réponses attendues (3 niveaux du sujet) et écrit les prédictions avec la couleur |
| `dataset.py` | Lit un fichier d'échiquiers par paquets de 50 000 lignes, pour limiter la mémoire |

En mode `--predict`, pour chaque ligne : FEN → `Position` → 909 nombres → réseau → classe (`Nothing` / `Check` / `Checkmate`) → couleur déduite du trait → `Check White`.

## Les outils `scripts/`

| Script | Rôle |
|---|---|
| `prepare_data.py` | Retire les doublons du jeu officiel, le coupe en 80 / 10 / 10 (entraînement, validation, test) |
| `chess_rules.py` | Règles complètes des échecs, vérifiées par perft : sert à étiqueter les positions générées |
| `generate_dataset.py` | Crée des positions à partir de parties Lichess, de parties et de plateaux aléatoires, en parallèle sur plusieurs cœurs |
| `merge_data.py` | Ajoute ces positions au jeu officiel, en écartant celles de la validation et du test |
| `train.py` | Lance un essai et range tout dans `runs/NNN_nom/` : config, historique, réseau, scores, graphiques, ligne dans `runs/summary.csv` |
| `experiments.py` | Le plan d'expériences (essais 001 à 025) : chaque essai change un réglage |
| `search.py` | Recherche aléatoire d'hyperparamètres (essai 018) |
| `evaluate.py` | Scores détaillés d'un réseau : matrice de confusion, précision / rappel / F1, par couleur, par nombre de pièces |
| `bench_parallel.py` | Mesure du gain de temps selon le nombre de cœurs |
| `plot.py`, `figures.py` | Tous les graphiques de `docs/images/` |

## Les tests

`make tests_run` lance 71 tests :

| Fichier | Ce qui est vérifié |
|---|---|
| `test_gradient.py` | Rétropropagation = gradient numérique |
| `test_xor.py` | Un neurone seul ne peut pas apprendre XOR ; une couche cachée y arrive |
| `test_tictactoe.py` | Le module apprend l'état d'une partie de morpion |
| `test_training.py` | Dropout, L2, arrêt anticipé, décroissance du pas, poids des classes, sauvegarde / chargement, programmes et code 84 |
| `test_fen.py` | Lecture des FEN, encodages, réponses et couleur |
| `test_attacks.py` | Cases attaquées : deux calculs indépendants comparés, cas précis |
| `test_chess_rules.py` | Règles d'échecs : valeurs perft publiées, mats, prise en passant, notation SAN |
| `test_prepare_data.py` | Découpage reproductible des données |
