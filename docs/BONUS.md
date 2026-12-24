# Bonus et pistes « Going further »

Le sujet propose plusieurs pistes pour aller plus loin. Ce document indique, pour chacune, ce qui a été fait, avec des preuves.

| Piste du sujet | État | Où |
|---|---|---|
| Calcul parallèle (multithreading, multicœur…) | ✅ fait et mesuré | [ci-dessous](#calcul-parallèle) |
| Plusieurs courbes d'apprentissage sur le même graphique | ✅ fait | [ci-dessous](#plusieurs-courbes-sur-un-graphique) |
| Évaluer l'apprentissage avec plusieurs métriques | ✅ fait | [ci-dessous](#plusieurs-métriques) |
| Optimisation des hyperparamètres (« Hyperparameter Optimization and Metaheuristics ») | ✅ recherche aléatoire | [ci-dessous](#recherche-dhyperparamètres) |
| Méthodes d'optimisation : mini-batch, initialisations, dropout | ✅ fait et comparé | [ci-dessous](#méthodes-doptimisation-de-lapprentissage) |
| Le générateur de réseaux `my_torch_generator` | ✅ fait | [ARCHITECTURE.md](ARCHITECTURE.md#créer-des-réseaux-en-ligne-de-commande) |
| Gestion des pats (stalemate) | ❌ non fait | [ci-dessous](#ce-qui-na-pas-été-fait) |
| Une IA qui joue aux échecs | ❌ non fait | [ci-dessous](#ce-qui-na-pas-été-fait) |

## Calcul parallèle

Le projet utilise le parallélisme à trois niveaux.

### 1. Étiquetage des positions sur plusieurs processus

`scripts/generate_dataset.py --jobs N` répartit les parties entre N processus (`multiprocessing.Pool`). Chaque processus rejoue des parties et étiquette les positions avec nos règles d'échecs. C'est la partie la plus lente de la création des données : environ 960 000 parties ont été traitées pour le réseau final.

On utilise des **processus** plutôt que des threads, parce qu'en Python un seul thread exécute du code Python à la fois (le verrou global, ou GIL). Des processus séparés n'ont pas cette limite.

### 2. Produits de matrices sur plusieurs threads

numpy confie les produits de matrices à OpenBLAS, qui sait les répartir sur plusieurs threads. C'est l'essentiel du temps d'un entraînement : passe avant et rétropropagation.

### 3. Plusieurs essais en même temps

`scripts/experiments.py` et `scripts/search.py` acceptent `--jobs N` : N essais tournent en parallèle dans des processus créés par `fork` (fonction `run_parallel` de `scripts/train.py`). Les données sont chargées une fois, avant le `fork`, et lues par tous les processus sans être recopiées en mémoire. C'est ce qui a permis de faire tourner les essais de la phase 1 en même temps.

### Mesure

`scripts/bench_parallel.py` mesure les deux premiers niveaux pour 1, 2, 4, 8 et 16 cœurs. Chaque mesure se fait dans un processus neuf, pour que le réglage du nombre de threads soit bien pris en compte.

- **Entraînement** : une epoch du réglage final (`attacks-909`, 512-256, batch 256) sur 100 000 positions. La lecture des positions n'est pas comptée.
- **Étiquetage** : 400 parties aléatoires, rejouées et étiquetées par `generate_dataset.py`.

Machine : AMD Ryzen 7 5700X (8 cœurs physiques, 16 threads), WSL Ubuntu, Python 3.12, numpy 2.5.4 avec OpenBLAS 0.3.34. Résultats bruts : [parallel.json](parallel.json).

| Cœurs | Entraînement (s) | Accélération | Étiquetage (s) | Accélération |
|---:|---:|---:|---:|---:|
| 1 | 10,0 | 1,00× | 17,4 | 1,00× |
| 2 | 7,7 | 1,30× | 9,5 | 1,83× |
| 4 | **5,7** | **1,75×** | 5,5 | 3,16× |
| 8 | 5,7 | 1,75× | 3,7 | 4,70× |
| 16 | 23,8 | **0,42×** | **3,1** | **5,61×** |

![Accélération selon le nombre de cœurs](images/22_parallel.png)

### Ce que la mesure montre

**L'étiquetage se parallélise bien** : 5,6 fois plus rapide sur 16 cœurs. Chaque partie est indépendante des autres, donc il n'y a presque rien à synchroniser. On n'atteint pas 16× pour deux raisons :
- une partie du travail reste faite par un seul processus : démarrage, lecture, puis tri et écriture des fichiers à la fin. C'est la **loi d'Amdahl** : la partie qui n'est pas parallèle limite le gain total ;
- 16 threads correspondent à 8 cœurs physiques (deux threads par cœur), qui se partagent les mêmes unités de calcul.

**L'entraînement, beaucoup moins** : 1,75× au mieux, et **16 threads sont 2,4 fois plus lents qu'un seul**. Un batch représente des produits de matrices de 256 × 909 par 909 × 512 : c'est trop petit pour répartir le calcul sur 16 threads. Le temps passé à les synchroniser dépasse le calcul gagné.

### Ce qu'on en a fait

Par défaut, numpy utilise **tous** les threads, donc nos entraînements tournaient dans la pire configuration. `my_torch/__init__.py` fixe maintenant **4 threads** par défaut, le meilleur résultat mesuré. Une valeur donnée dans l'environnement (`OPENBLAS_NUM_THREADS`) reste prioritaire.

| Avec le réseau final | 16 threads (avant) | 4 threads (maintenant) |
|---|---:|---:|
| Une epoch sur 100 000 positions | 23,8 s | **6,0 s** |
| `my_torch_analyzer --predict` sur 100 000 lignes | 9,6 s | **7,3 s** |

Les prédictions sont identiques dans les deux cas. Les essais 023 à 025 ont été entraînés avant cette correction : leurs temps par epoch (environ 500 à 600 s) seraient plus courts aujourd'hui.

Pour refaire la mesure :

```
python3 scripts/bench_parallel.py --data data/prepared --size 100000 --games 400 --out docs/parallel.json
python3 scripts/bench_parallel.py --plot docs/parallel.json docs/images/22_parallel.png
```

## Plusieurs courbes sur un graphique

`scripts/plot.py curves` superpose les courbes de plusieurs essais. On les compare d'un coup d'œil :

| Graphique | Ce qu'il compare |
|---|---|
| ![](images/02_learning_rates.png) | 5 learning rates : coût sur la validation |
| ![](images/04_optimizers.png) | SGD, SGD + momentum, Adam |
| ![](images/05_inits.png) | He, Xavier, LeCun, naïve |
| ![](images/06_activations.png) | ReLU, tanh, sigmoïde |
| ![](images/07_capacity.png) | Largeurs et profondeurs |
| ![](images/08_protections.png) | Sans protection, arrêt anticipé, dropout, L2 |
| ![](images/11_dataset_size.png) | 10 %, 25 %, 50 %, 100 % des données |

Chaque essai a aussi ses propres courbes, entraînement et validation superposés, dans `runs/NNN_nom/learning_curves.png`. L'écart entre les deux courbes montre le surapprentissage.

## Plusieurs métriques

L'accuracy seule cache des problèmes : un réseau qui répond toujours `Nothing` aurait déjà 42 % sur le jeu officiel. Chaque essai est donc mesuré avec :

| Métrique | Ce qu'elle dit |
|---|---|
| Coût (cross-entropy) | À quel point le réseau est sûr de ses bonnes réponses |
| Accuracy | Part de bonnes réponses |
| **Précision** par classe | Quand il annonce « mat », a-t-il raison ? |
| **Rappel** par classe | Quand il y a mat, le trouve-t-il ? |
| **F1** par classe et **macro F1** | Moyenne de précision et rappel ; la macro F1 donne le même poids à chaque classe, même rare |
| **Matrice de confusion** | Quelle classe est prise pour quelle autre |
| Accuracy **par couleur au trait** | Le réseau est-il aussi bon pour les blancs que pour les noirs ? |
| Accuracy **par nombre de pièces** | Fin de partie, milieu, début |
| Écart train-val | Mesure directe du surapprentissage |
| Temps par epoch | Coût de chaque réglage |

Code : `my_torch/metrics.py` (confusion, précision, rappel, F1) et `scripts/evaluate.py` (le reste). Tout est noté dans `runs/summary.csv`, une ligne par essai.

## Recherche d'hyperparamètres

`scripts/search.py` fait une **recherche aléatoire** :
- 20 configurations tirées au hasard parmi 5 architectures, 3 learning rates, 4 tailles de batch, 3 dropouts, 4 valeurs de L2 et 3 décroissances du pas ;
- chacune est entraînée brièvement avec arrêt anticipé ;
- elles sont classées sur la validation (essai 018).

Pourquoi aléatoire plutôt qu'en grille : à budget égal, quand un seul réglage compte vraiment, chaque essai aléatoire en teste une valeur différente, alors qu'une grille répète les mêmes valeurs.

![Recherche aléatoire](images/12_search.png)

## Méthodes d'optimisation de l'apprentissage

Le sujet cite le dropout, la descente par mini-batch et les stratégies d'initialisation. Toutes sont codées et comparées :

| Méthode | Options codées | Essai |
|---|---|---|
| Descente de gradient | Par mini-batch, taille réglable (1 = stochastique) | 003 |
| Optimiseurs | SGD, SGD + momentum, Adam | 004 |
| Initialisation | He, Xavier, LeCun, naïve | 005 |
| Dropout | Par couche, réglable | 011 |
| Régularisation L2 | Réglable | 012 |
| Décroissance du pas | Par paliers, exponentielle | 013 |
| Arrêt anticipé | Patience et progrès minimal réglables, retour aux meilleurs poids | 010 |
| Poids des classes | « balanced » ou liste | 014 |

Le détail des choix est dans [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

## Ce qui n'a pas été fait

- **Pats (stalemate)**. Le sujet le présente comme un bonus « as there are quite few configurations ». Le jeu officiel ne contient aucun pat, et nos règles savent déjà les reconnaître (`classify` renvoie `Stalemate`). Il faudrait générer des positions de pat, ajouter une 4e sortie au réseau et le réentraîner. Aujourd'hui, un pat est lu sans erreur et compté comme `Nothing`.
- **IA qui joue aux échecs**. Hors du périmètre : le réseau évalue l'état d'une position, il ne choisit pas de coup.
