# Hyperparamètres du réseau final

Un **hyperparamètre** est un réglage choisi avant l'entraînement, que le réseau n'apprend pas lui-même : nombre de couches, pas d'apprentissage, taille des batchs… Ce document donne, pour chaque hyperparamètre du réseau final (`configs/025_attacks_combined_512.conf`), la valeur choisie, la raison du choix, les autres valeurs testées et l'essai qui le prouve. Les essais sont détaillés dans [EXPERIMENTS.md](EXPERIMENTS.md).

Rappel de mesure :
- **Phase 1** (essais 001 à 018) : échantillon de 40 000 positions, marge d'erreur d'environ ±1,4 point. Un écart de moins de 2 points ne prouve rien.
- **Phase 2** (essais 017, 019 à 026) : jeu complet, marge d'environ ±0,2 point.

## Résumé

| | Hyperparamètre | Valeur finale | Testé aussi | Preuve |
|---|---|---|---|---|
| **Modèle** | Entrées | 909 (`attacks-909`) | 781 (`onehot`, `flipped`), 769 | 015, 021, 024 |
| | Couches cachées | 2 : 512 puis 256 neurones | 0, 1, 2, 3, 4 couches ; 128-64 à 1024-512 | 007, 008, 021 |
| | Activation cachée | ReLU | tanh, sigmoïde | 006 |
| | Sortie | 3 neurones, softmax | 5 neurones | 016 |
| | Initialisation | He | Xavier, LeCun, naïve | 005 |
| | Dropout | 0,2 | 0, 0,1, 0,3, 0,5 | 011, 018, 021 |
| **Algorithme** | Coût | cross-entropy | MSE (disponible) | choix théorique |
| | Optimiseur | Adam | SGD, SGD + momentum | 004 |
| | Learning rate | 0,001 | 0,0001 à 0,01 | 002, 018 |
| | Décroissance du pas | aucune | par paliers, exponentielle | 013 |
| | Batch | 256 | 32, 64, 128, 512, 1024 | 003, 018 |
| | Epochs maximum | 30 | 20, 60 | 009, 010 |
| | Arrêt anticipé | patience 5, min_delta 0,0001 | aucune, 3, 10 | 010 |
| | L2 | 0,0001 | 0, 1e-5, 1e-3 | 012, 018, 021 |
| | Poids des classes | aucun | « balanced » | 014 |
| | Mélange | oui, à chaque epoch | — | choix théorique |
| | Seed | 42 | 1, 2, 3 | 019 |

## Hyperparamètres du modèle

### Entrées : 909 valeurs (`attacks-909`)

- **Ce que c'est** : chaque position est transformée en 909 nombres, 0 ou 1 :
  - 768 pour les pièces (12 types × 64 cases) ;
  - 1 pour le trait ;
  - 4 pour les roques ;
  - 8 pour la colonne de prise en passant ;
  - 64 pour les cases attaquées par le camp au trait ;
  - 64 pour les cases attaquées par l'adversaire.
  La position est toujours vue du point de vue du camp au trait.
- **Pourquoi** :
  - Voir la position du côté du camp au trait fait des deux couleurs un seul problème : +4,9 points sur l'échantillon (015), +5,4 points sur le jeu complet (021).
  - Les cases attaquées donnent au réseau l'information qui sépare échec et mat : +2,9 points à réglage égal (024, 92,7 % → 95,6 %).
  - Les roques et la prise en passant sont gardés : une prise en passant peut être la seule parade à un mat, et les retirer ne fait rien gagner (015).
- **Pas de** « le roi est en échec » ni de « nombre de coups légaux » : ce serait donner la réponse au réseau.

### Couches cachées : 512 puis 256 neurones

- **Ce que c'est** : deux couches entre l'entrée et la sortie, de 512 puis 256 neurones (598 019 paramètres en tout).
- **Pourquoi** :
  - **Sans couche cachée, le réseau plafonne** (57,8 %, essai 008) : le problème n'est pas linéaire.
  - Sur l'échantillon de 40 000 positions, la taille ne change presque rien (007, 008) : le manque de données limitait tout.
  - Sur le jeu complet, 512-256 avec dropout et L2 est le meilleur réglage testé : 92,7 % (021). Plus large, c'est surtout plus lent : 70,8 s par epoch pour 1024-512, contre 28,0 s pour 512-256 et 11,5 s pour 256-128 (007).
- **Forme en entonnoir** (512 → 256 → 3) : chaque couche résume la précédente, de plus en plus abstraite.

### Activation cachée : ReLU

- **Ce que c'est** : `max(0, z)`. Les valeurs positives passent, les négatives deviennent 0.
- **Pourquoi** :
  - Son gradient vaut 1 pour les valeurs positives : il ne s'écrase pas en traversant les couches, contrairement à la sigmoïde.
  - Elle est simple à calculer.
  - La sigmoïde est la plus lente et la moins bonne (58,2 % à l'essai 006).
- **Alternative restée ouverte** : tanh a fait 64,3 % contre 61,3 % pour ReLU sur l'échantillon (006), un écart à la limite de la marge d'erreur. Il n'a pas été vérifié sur le jeu complet. ReLU a été gardée parce que tout le reste a été réglé avec elle.

### Sortie : 3 neurones, softmax

- **Ce que c'est** : un neurone par classe (`Nothing`, `Check`, `Checkmate`). Softmax transforme les 3 scores en probabilités qui somment à 1.
- **Pourquoi 3 et pas 5** (avec la couleur) : la couleur se déduit toujours du trait, ce qui est vérifié sur les 423 019 lignes officielles qui portent une couleur. Le réseau n'a pas à apprendre une règle exacte. 5 sorties ne font pas mieux de façon mesurable (016).
- **Pourquoi softmax** : les classes s'excluent (une position ne peut pas être à la fois échec et mat). Softmax donne une vraie distribution de probabilité, et elle va de pair avec la cross-entropy.

### Initialisation : He

- **Ce que c'est** : les poids de départ sont tirés au hasard avec un écart-type de `√(2 / nombre d'entrées)`.
- **Pourquoi** :
  - Elle est conçue pour ReLU : le signal garde la même taille d'une couche à l'autre.
  - He, Xavier et LeCun sont équivalentes ici (61,3 %, 61,9 % et 62,4 %, dans la marge, essai 005).
  - L'initialisation naïve (écart-type 1) part d'un coût de 16 et reste à 10,3 après 20 epochs : elle montre pourquoi l'initialisation compte.

### Dropout : 0,2

- **Ce que c'est** : à chaque passage d'entraînement, 20 % des neurones cachés sont éteints au hasard. Jamais en prédiction.
- **Pourquoi** : le réseau ne peut pas compter sur un neurone en particulier, il doit répartir ce qu'il apprend. C'est une protection contre le surapprentissage.
  - Sur l'échantillon, 0,1 à 0,5 réduisent la remontée du coût de validation (011).
  - La recherche aléatoire place le dropout 0,2 dans ses meilleures configurations (018).
  - Avec 0,5, le réseau apprend plus lentement.
- **Pas sur la sortie** : le module refuse le dropout sur la dernière couche, car il fausserait les probabilités.

## Hyperparamètres de l'algorithme

### Coût : cross-entropy

- **Ce que c'est** : `−log(probabilité donnée à la bonne classe)`. Le coût est grand quand le réseau est sûr de lui et se trompe.
- **Pourquoi** :
  - C'est le coût adapté à une classification avec softmax.
  - Son gradient avec softmax se simplifie en `sortie − cible`, ce qui le rend stable et rapide.
  - La MSE est disponible, mais elle donne des gradients minuscules quand le réseau se trompe avec assurance.

### Optimiseur : Adam

- **Ce que c'est** : une descente de gradient où chaque poids a son propre pas. Le pas s'adapte à la moyenne de ses gradients récents (élan) et à leur taille.
- **Pourquoi** (essai 004) :
  - Adam converge en quelques epochs : 61,3 %.
  - SGD + momentum : 58,2 %, encore en progrès à l'epoch 11.
  - SGD seul : 48,2 %, encore en train de monter à l'epoch 20 : il n'a pas convergé.
- **Réglages d'Adam** : les valeurs standard (β1 = 0,9, β2 = 0,999, ε = 1e-8).

### Learning rate : 0,001

- **Ce que c'est** : la taille des pas de la descente de gradient.
- **Pourquoi** (essai 002) :
  - Plus le pas est grand, plus le surapprentissage arrive tôt (epoch 2 à 0,01).
  - 0,0001 est stable mais lent : meilleure epoch 14.
  - Les scores entre 0,0003 et 0,01 sont dans la marge d'erreur.
  - 0,001 est la valeur standard d'Adam et un bon compromis. La recherche aléatoire ne trouve pas mieux de façon nette (018).

### Décroissance du pas : aucune

- **Ce que c'est** : réduire le pas au fil des epochs (par paliers ou de façon exponentielle).
- **Pourquoi aucune** : aucun gain mesurable (61,3 % et 61,6 % contre 61,3 %, essai 013). Adam adapte déjà le pas de chaque poids. Le module garde l'option.

### Batch : 256

- **Ce que c'est** : le nombre de positions traitées avant chaque mise à jour des poids (descente de gradient par mini-batch).
- **Pourquoi** (essai 003) :
  - Le score bouge peu : 62,4 % à 32, 60,6 % à 1024, à la limite de la marge.
  - Le temps change beaucoup : 33,5 s par epoch à 32, 11,5 s à 256, 9,0 s à 1024.
  - 256 est le compromis. Assez grand pour que les calculs de matrices soient efficaces, assez petit pour garder un peu de bruit utile et faire beaucoup de mises à jour par epoch.

### Epochs : 30 au maximum, arrêt anticipé avec patience 5

- **Ce que c'est** : une epoch est un passage complet sur les données. L'arrêt anticipé stoppe l'entraînement quand le coût de validation ne baisse plus depuis 5 epochs, puis remet les poids de la meilleure epoch.
- **Pourquoi** :
  - Sans protection, 60 epochs mènent à 100 % sur l'entraînement et à un coût de validation multiplié par 4 (009).
  - L'arrêt anticipé stoppe aux epochs 6, 8 ou 13 selon la patience (3, 5 ou 10), avec le même score (010).
  - **5** laisse passer les petites oscillations de la validation sans gaspiller d'epochs.
  - Le réseau final s'arrête à l'epoch 18 et garde l'epoch 13.
  - 30 epochs est un plafond de sécurité, jamais atteint.
- **min_delta 0,0001** : une baisse plus petite ne compte pas comme un progrès, ce qui évite de continuer pour du bruit.

### L2 : 0,0001

- **Ce que c'est** : une pénalité sur la taille des poids. On ajoute `0,0001 × poids` au gradient, ce qui tire les poids vers 0. Les biais ne sont pas pénalisés.
- **Pourquoi** :
  - Des poids plus petits donnent une fonction plus régulière, qui généralise mieux.
  - Sur l'échantillon, 1e-5 à 1e-3 réduisent le surapprentissage (012).
  - Combinée au dropout sur le jeu complet, l'écart train-val tombe à 0,009 (021).
  - 1e-3 freine trop un grand réseau ; 1e-4 est le compromis.
- **Effet secondaire mesuré et corrigé** : avec L2, des poids inutiles deviennent infiniment petits (« dénormaux »), ce qui rendait les calculs 12 fois plus lents. Les optimiseurs les remettent à 0 (voir les incidents dans EXPERIMENTS.md).

### Poids des classes : aucun

- **Ce que c'est** : donner plus de poids, dans le coût, aux classes rares.
- **Pourquoi aucun** :
  - Aucun gain, même sur le rappel de `Checkmate` (014).
  - Les données d'entraînement finales sont presque équilibrées (1,21 M `Nothing`, 1,17 M `Check`, 1,10 M `Checkmate`), car les positions générées ont été équilibrées.

### Mélange : à chaque epoch

Les positions sont remises dans un nouvel ordre au hasard à chaque epoch. Sans ça, le réseau verrait toujours les mêmes batchs, et l'ordre du fichier, trié par classe, biaiserait les mises à jour.

### Seed : 42

- **Ce que c'est** : le point de départ du hasard (poids initiaux, mélange, dropout). La même seed redonne exactement le même entraînement : l'essai 025, relancé après une interruption, redonne 94,03 % à sa première epoch.
- **Le résultat ne dépend pas de la chance** : avec les seeds 1, 2, 3 et 42, le même réglage donne 92,79 % ± 0,17 (019), un écart bien plus petit que les gains de chaque étape.

## Comment les valeurs ont été cherchées

1. **Un réglage à la fois** (essais 002 à 016) : chaque essai change une seule valeur par rapport à la référence 001. On sait ainsi ce qui produit chaque effet.
2. **Recherche aléatoire** (essai 018, `scripts/search.py`) : 20 combinaisons tirées au hasard dans un espace de valeurs. Elle couvre mieux l'espace qu'une grille à budget égal. Résultat : les meilleures combinaisons ont dropout 0,2 et L2, mais gagnent moins que le changement d'encodage.
3. **Confirmation sur le jeu complet** (021 à 025) : les réglages retenus sont combinés, puis vérifiés avec beaucoup plus de données, où la marge d'erreur est 7 fois plus petite.
4. **Stabilité** (019) : plusieurs seeds, pour vérifier que les gains ne sont pas dus au hasard.

![Learning rates](images/02_learning_rates.png)
![Optimiseurs](images/04_optimizers.png)
![Capacité](images/07_capacity.png)
![Recherche aléatoire](images/12_search.png)
