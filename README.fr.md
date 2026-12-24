# ♟️ MyTorch

[🇬🇧 English version](README.md) · 🇫🇷 Français

**Une bibliothèque de réseaux de neurones écrite de zéro, qui apprend à lire une partie d'échecs.**

On lui montre un échiquier, elle répond : rien à signaler, échec, ou échec et mat, et contre quelle couleur. Résultat : **95,94 % de bonnes réponses sur 71 554 positions qu'elle n'avait jamais vues.**

`Python` `numpy` `Réseaux de neurones` `Rétropropagation` `Calcul parallèle`

<!-- partie -->
![Fin de la partie Carlsen – Karjakin en 3D, avec les réponses du réseau à chaque coup](docs/images/partie_3d.gif)

La fin de Carlsen – Karjakin, départage du championnat du monde 2016. Les barres montrent les vraies réponses de notre réseau, qui a juste sur les 102 positions. Karjakin a abandonné après 50. Dh6+ ; le mat affiché est l'une des deux suites forcées.

🎬 [La partie entière en vidéo](docs/images/partie_3d.mp4)
<!-- /partie -->

**Sommaire :** [Le projet](#le-projet) · [Technologies](#technologies) · [Comment ça marche](#comment-ça-marche) · [Résultats](#résultats) · [Ce qu'on a appris](#ce-quon-a-appris) · [Utiliser le projet](#utiliser-le-projet)

## Le projet

PyTorch et TensorFlow permettent de créer un réseau de neurones en quelques lignes, sans voir ce qui se passe dedans. Ici, le but est l'inverse : **reconstruire cette mécanique soi-même**, puis prouver qu'elle marche sur un vrai problème.

Le projet a donc deux parties :

1. **Une bibliothèque générique**, `my_torch/`, qui crée, entraîne, sauvegarde et recharge des réseaux de neurones. Elle ne sait rien des échecs.
2. **Un analyseur d'échecs**, `analyzer/`, qui s'en sert pour dire si un roi est en échec ou mat.

La règle du jeu : aucune bibliothèque de réseaux de neurones. Seul numpy est autorisé, pour multiplier des matrices.

Pourquoi c'est difficile ? Un ordinateur peut calculer un mat avec les règles. Notre réseau, lui, ne calcule aucun coup : il doit reconnaître la situation d'un regard, à partir d'exemples.

Le projet a été réalisé en binôme, pendant mes études à EPITECH, entre octobre et novembre 2026.

## Technologies

| Outil | À quoi il sert |
|---|---|
| **Python 3** | Tout le projet, environ 4 000 lignes |
| **numpy** | Les calculs sur les matrices, et rien d'autre |
| **matplotlib** | Les graphiques du journal d'expériences |
| **multiprocessing** | Préparer des millions de positions sur 16 cœurs |
| **unittest** | 71 tests : calcul des gradients, règles d'échecs, sauvegarde, etc. |
| **Parties Lichess** | Des positions tirées de vraies parties, dans le domaine public |

**Écrit à la main :** les couches de neurones, la rétropropagation, les optimiseurs Adam et SGD, les fonctions d'activation et de coût, l'initialisation des poids, le dropout, la régularisation L2, l'arrêt anticipé, le format de sauvegarde, et les règles complètes des échecs pour étiqueter nos propres données.

## Comment ça marche

```
Échiquier (FEN) ─► 909 nombres ─► 512 neurones ─► 256 neurones ─► 3 réponses
                                                                  rien · échec · mat
```

**1. Traduire l'échiquier en nombres.** Un réseau ne comprend que des nombres. Chaque position devient une liste de 909 valeurs, 0 ou 1 : où est chaque pièce, qui doit jouer, et quelles cases sont attaquées par chaque camp.

**2. Faire passer ces nombres dans le réseau.** Chaque couche combine les valeurs de la précédente avec ses poids. Le réseau final en a 598 019. La dernière couche donne une probabilité à chacune des trois réponses.

**3. Apprendre de ses erreurs.** À l'entraînement, on compare la réponse du réseau à la bonne. La rétropropagation remonte les couches pour trouver quels poids ont causé l'erreur, et l'optimiseur Adam les corrige un peu. On recommence sur 3,5 millions de positions, plusieurs fois.

**4. Éviter le par cœur.** Le dropout éteint des neurones au hasard, la régularisation L2 garde les poids petits, et l'arrêt anticipé stoppe tout dès que le réseau ne progresse plus sur des positions nouvelles.

La couleur n'a pas besoin d'être apprise : seul le joueur qui doit jouer peut être en échec.

## Résultats

| Situation | Précision | Rappel | Score F1 |
|---|---|---|---|
| Rien à signaler | 0,998 | 0,997 | 0,998 |
| Échec | 0,972 | 0,911 | 0,940 |
| Échec et mat | 0,882 | 0,964 | 0,921 |

Les positions de test ont été mises de côté dès le début et n'ont servi qu'une fois, à la toute fin. Le programme analyse 100 000 positions en 7 secondes environ.

Le premier réseau n'atteignait que 61 %. Il a fallu 26 essais documentés pour en arriver là :

<!-- courbe -->
![Progression du réseau, de 61,3 % à 96,1 % de bonnes réponses en validation](docs/images/progression.png)
<!-- /courbe -->

## Ce qu'on a appris

**Ce que le réseau voit compte plus que sa taille.** Lui montrer l'échiquier du point de vue du joueur qui doit jouer a fait gagner 5 points. Lui indiquer les cases attaquées, presque 3 de plus.

**Ajouter des données ne règle pas tout.** À un moment, un million de positions supplémentaires n'a rien changé. Il fallait d'abord donner la bonne information au réseau. Ensuite, les données sont redevenues utiles.

**Un réseau peut faire semblant d'apprendre.** Le premier avait 100 % à l'entraînement et 61 % sur des positions nouvelles : il récitait. Nous avons appris à repérer ce piège et à le corriger.

**Plus de cœurs ne veut pas dire plus vite.** Avec 16 threads, l'entraînement était 4 fois plus lent qu'avec 4 : nos matrices sont trop petites pour être autant découpées.

**Mesurer avant de décider.** Un seul réglage changé par essai, des résultats notés, y compris les échecs. Tout est dans le [journal d'expériences](docs/EXPERIMENTS.md).

## Utiliser le projet

### Installer

Il faut Python 3. Un réseau déjà entraîné est fourni.

```sh
git clone https://github.com/Mimo1709/MyTorch.git
cd MyTorch
pip install -r requirements.txt
make
```

### Analyser des positions

Chaque ligne du fichier décrit un échiquier en notation FEN, le format standard des échecs. La plupart des sites d'échecs savent l'exporter.

```sh
echo "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3" > positions.txt
./my_torch_analyzer --predict my_torch_network_final.nn positions.txt
```

Le programme écrit une réponse par ligne : `Nothing`, `Check White`, `Check Black`, `Checkmate White` ou `Checkmate Black`. La couleur est celle du camp qui donne l'échec ou le mat.

### Créer et entraîner son propre réseau

```sh
# Crée un réseau vierge à partir d'une configuration
./my_torch_generator configs/025_attacks_combined_512.conf 1

# L'entraîne sur un fichier de positions, chacune suivie de la bonne réponse
./my_torch_analyzer --train --save mon_reseau.nn 025_attacks_combined_512_1.nn positions_etiquetees.txt
```

### Utiliser la bibliothèque pour autre chose

`my_torch` marche sur d'autres problèmes. Ici, il apprend le « ou exclusif » :

```python
import numpy as np
from my_torch.network import Network

reseau = Network.from_config({
    "seed": 42,
    "network": {"input_size": 2, "init": "he",
                "layers": [{"size": 8, "activation": "tanh"},
                           {"size": 2, "activation": "softmax"}]},
    "training": {"optimizer": {"name": "adam", "learning_rate": 0.01},
                 "batch_size": 4, "epochs": 500},
})

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])
reseau.train(X, y)
print(reseau.predict(X))   # [0 1 1 0]
```

### Lancer les tests

```sh
make tests_run
```

## S'y retrouver dans le code

| Dossier | Contenu |
|---|---|
| `my_torch/` | La bibliothèque : couches, activations, optimiseurs, entraînement, sauvegarde |
| `analyzer/` | La partie échecs : lecture des positions, cases attaquées, réponses |
| `scripts/` | Préparation des données, entraînement, mesures, graphiques |
| `configs/` | Une configuration par essai |
| `tests/` | Les tests |
| `docs/` | La documentation détaillée |

Pour aller plus loin : [architecture](docs/ARCHITECTURE.md) · [décisions](docs/DECISIONS.md) · [hyperparamètres](docs/HYPERPARAMETERS.md) · [référence technique complète](docs/TECHNIQUE.md)

## Limites

Le réseau estime, il ne calcule pas les coups légaux. Son erreur la plus fréquente est de prendre un échec pour un mat, par exemple quand une pièce peut encore s'interposer.
