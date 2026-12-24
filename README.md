# ♟️ MyTorch

**Une bibliothèque de réseaux de neurones écrite de zéro, qui apprend à lire une partie d'échecs.**

On lui montre un échiquier, elle répond : rien à signaler, échec, ou échec et mat, et contre quelle couleur. Pas de PyTorch ni de TensorFlow : les couches, l'apprentissage et les optimiseurs sont codés à la main en Python, avec numpy pour seul outil de calcul.

<!-- partie -->
![Fin de la partie Carlsen – Karjakin en 3D, avec les réponses du réseau à chaque coup](docs/images/partie_3d.gif)

La fin de Carlsen – Karjakin, départage du championnat du monde 2016. Les barres montrent les vraies réponses de notre réseau, qui a juste sur les 102 positions. Karjakin a abandonné après 50. Dh6+ ; le mat affiché est l'une des deux suites forcées.

🎬 [Voir la partie entière en vidéo](docs/images/partie_3d.mp4)
<!-- /partie -->

## Le résultat

**95,94 % de bonnes réponses sur 71 554 positions que le réseau n'avait jamais vues.**

| Situation | Score F1 |
|---|---|
| Rien à signaler | 0,998 |
| Échec | 0,940 |
| Échec et mat | 0,921 |

## Ce qu'on a appris en route

Le premier réseau apprenait par cœur : 100 % à l'entraînement, 61 % sur des positions nouvelles. Trois idées ont tout changé, au fil de 26 essais documentés :

1. **Montrer le plateau du point de vue du joueur qui doit jouer.** Les deux couleurs deviennent un seul problème.
2. **Donner beaucoup plus d'exemples.** Près de 3,5 millions de positions, dont une grande partie tirée de vraies parties Lichess.
3. **Indiquer les cases attaquées par chaque camp.** À données égales, la validation passe de 92,7 % à 95,6 %.

<!-- courbe -->
![Progression du réseau, de 61,3 % à 96,1 % de bonnes réponses en validation](docs/images/progression.png)
<!-- /courbe -->

La leçon : mieux choisir ce que le réseau voit a compté plus que l'agrandir. Les essais ratés sont aussi dans le [journal d'expériences](docs/EXPERIMENTS.md).

## Essayer

Il faut Python 3. Un réseau déjà entraîné est fourni.

```sh
pip install -r requirements.txt
make

echo "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3" > positions.txt
./my_torch_analyzer --predict my_torch_network_final.nn positions.txt
```

Chaque ligne du fichier décrit un échiquier en notation FEN, le format standard des échecs. La plupart des sites d'échecs savent l'exporter.

## Ce que contient la bibliothèque

- Couches denses, dropout, et activations ReLU, sigmoïde, tanh et softmax
- Optimiseurs Adam et SGD avec momentum, régularisation L2, arrêt anticipé
- Sauvegarde et reprise d'un réseau, génération depuis un simple fichier de configuration
- Des tests sur d'autres problèmes, comme le morpion, pour vérifier qu'elle n'est pas limitée aux échecs

## Limites

Le réseau estime, il ne calcule pas les coups légaux. Son erreur la plus fréquente est de prendre un échec pour un mat, par exemple quand une pièce peut encore s'interposer.

Pour aller plus loin : [architecture](docs/ARCHITECTURE.md) · [décisions](docs/DECISIONS.md) · [hyperparamètres](docs/HYPERPARAMETERS.md) · [référence technique complète](docs/TECHNIQUE.md)

## Contexte

Projet réalisé en binôme pendant mes études à EPITECH. Mon binôme a préféré ne pas être cité.
