# Décisions du projet

Pour chaque décision importante, ce document donne :

- **le problème** à résoudre ;
- **les alternatives** envisagées ;
- **le choix** fait et sa **justification** ;
- **l'impact** mesuré, avec l'essai qui le prouve.

Les essais sont détaillés dans [EXPERIMENTS.md](EXPERIMENTS.md), les hyperparamètres dans [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

## Résumé

| # | Décision | Choix | Impact mesuré |
|---|---|---|---|
| D1 | Langage | Python + numpy | Projet complet et testé ; calculs de matrices en code natif (OpenBLAS) |
| D2 | Organisation du code | Module réseau séparé de la partie échecs | Le module apprend aussi XOR et le morpion sans changement |
| D3 | Fichier de configuration | JSON validé | Une faute de frappe est refusée au lieu d'être ignorée |
| D4 | Ce que le réseau prédit | 3 classes, couleur déduite du trait | Règle exacte sur 423 019 lignes ; aucun point perdu |
| D5 | Point de vue | Position vue par le camp au trait | +5,4 points (82,6 % → 88,0 %) |
| D6 | Informations données au réseau | Cases attaquées en plus des pièces | +2,9 points (92,7 % → 95,6 %) |
| D7 | Type de réseau | Perceptron multicouche 512-256 | 92,7 % contre 88,0 % pour la référence plus petite, à protections égales |
| D8 | Format de sauvegarde | Archive numpy `.npz` sans pickle | 2,9 Mo, chargement sûr, réseau autonome |
| D9 | Lutte contre le surapprentissage | Arrêt anticipé + dropout + L2 + données | Écart train-val de 0,078 → 0,002 |
| D10 | Données d'entraînement | Positions générées et étiquetées par nos règles | +1,2 point (022), puis +0,5 point avec D6 (025) |
| D11 | Mesure honnête du score | Doublons retirés, test utilisé une seule fois | Validation 96,1 % ≈ test 95,94 % |
| D12 | Calcul parallèle | Processus pour les données, 4 threads pour l'entraînement | Étiquetage 5,6× plus rapide ; epoch 4× plus rapide qu'avec le défaut de numpy |

---

## D1 — Langage : Python + numpy

**Problème** : coder un réseau de neurones sans librairie de réseaux, avec assez de vitesse pour entraîner sur des millions de positions, en moins de deux semaines.

| Alternative | Pour | Contre |
|---|---|---|
| C ou C++ | Très rapide | Produits de matrices à écrire et optimiser soi-même ; beaucoup de code pour la mémoire et les fichiers ; plus de bugs possibles |
| Python pur | Simple | Une boucle Python par multiplication : des centaines de fois trop lent |
| **Python + numpy** | Calculs de matrices en code natif optimisé ; code court et lisible | Le reste du Python (lecture des FEN) est plus lent |

**Choix et justification** :
- Le sujet autorise les librairies « to handle linear algebra » : numpy fait exactement ça et rien de plus.
- Tout ce qui fait un réseau est écrit à la main : couches, passe avant, rétropropagation, coûts, optimiseurs, initialisation, dropout, sauvegarde.
- Le prof a validé ce choix.

**Impact** :
- Le projet a été fini avec 26 essais.
- Une epoch sur 3,48 M positions prend environ 10 min avec les réglages par défaut de numpy, et moins depuis D12.
- La rétropropagation est vérifiée par gradient numérique.
- Le coût du choix : lire et encoder les FEN prend l'essentiel des 7 s nécessaires pour prédire 100 000 lignes.

## D2 — Organisation : un module réseau séparé de la partie échecs

**Problème** : le sujet demande un module réseau réutilisable *et* un analyseur d'échecs.

| Alternative | Contre |
|---|---|
| Un seul programme qui mélange les deux | Le réseau ne serait pas réutilisable, et chaque changement côté échecs risquerait de casser le réseau |
| **`my_torch/` sans aucune notion d'échecs, `analyzer/` qui l'utilise** | — |

**Justification** :
- Le module ne sait pas ce qu'est une FEN : il reçoit des tableaux de nombres et des numéros de classes.
- L'encodage, les règles et l'affichage des réponses sont dans `analyzer/`.
- Les dépendances vont dans un seul sens (`analyzer` → `my_torch`).

**Impact** :
- Le même module apprend XOR et le morpion (`tests/test_xor.py`, `tests/test_tictactoe.py`).
- Ajouter les cases attaquées (D6) n'a demandé **aucun changement** dans `my_torch/`.

## D3 — Fichier de configuration : JSON validé

**Problème** : décrire un réseau (couches, activations, réglages d'entraînement) pour générer des réseaux vierges, comme le propose le sujet.

| Alternative | Contre |
|---|---|
| Arguments en ligne de commande | Illisible au-delà de quelques réglages ; pas de trace de l'essai |
| YAML | Demande une librairie en plus |
| Format texte maison | Un analyseur à écrire et à tester |
| **JSON** | Lu par la librairie standard ; lisible ; imbriqué (une liste de couches) |

**Justification** :
- Un `.conf` par essai dans `configs/` : chaque essai est reproductible.
- Les clés inconnues dans `training` sont **refusées**, pour qu'une faute de frappe (`"learnig_rate"`) ne soit pas ignorée en silence.
- Toutes les valeurs sont vérifiées (tailles positives, dropout entre 0 et 1…).

**Impact** :
- 52 configurations dans `configs/`, une par essai, plus la référence.
- `my_torch_generator` crée autant de réseaux vierges que voulu à partir de l'une d'elles.

## D4 — Ce que le réseau prédit : 3 classes, la couleur vient du trait

**Problème** : la réponse complète a 5 valeurs (`Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`).

| Alternative | Contre |
|---|---|
| 5 sorties | Le réseau doit apprendre une règle que l'on connaît déjà, avec des classes plus petites |
| Deux réseaux (type, puis couleur) | Deux fois plus de choses à entraîner, pour rien |
| **3 sorties + règle** : c'est le camp qui ne joue pas qui donne l'échec | — |

**Justification** : c'est une règle des échecs. On ne peut pas être en échec après avoir joué son propre coup. Elle a été vérifiée sur **les 423 019 lignes officielles** qui portent une couleur, **sans aucune exception**.

**Impact** :
- 5 sorties ne font pas mieux de façon mesurable (63,2 % contre 61,3 %, dans la marge, essai 016).
- Le réseau final obtient exactement le même score en 3 classes et au format complet avec la couleur (95,94 % sur le test, vérifié avec `my_torch_analyzer`).
- La moulinette valide « Full + color » au niveau « High accuracy ».

## D5 — Point de vue : la position est vue par le camp au trait (`flipped`)

**Problème** : avec un encodage brut, une position où les blancs jouent et la même où les noirs jouent sont deux problèmes différents pour le réseau.

| Alternative | Impact mesuré |
|---|---|
| `onehot-781` : encodage brut | 61,3 % (échantillon), 82,6 % (jeu complet) |
| `no-castling-769` : sans roques ni prise en passant | 60,7 % : aucun gain, et on perd une information parfois décisive |
| **`flipped-781`** : si les noirs jouent, on retourne l'échiquier et on échange les couleurs | **66,2 %** (échantillon), **88,0 %** (jeu complet) |

**Justification** : les règles d'échecs sont les mêmes pour les deux couleurs. En retournant, le réseau n'apprend qu'**un seul** problème, avec deux fois plus d'exemples pour chaque motif.

**Impact** : +4,9 points sur l'échantillon (015), +5,4 points sur le jeu complet (021). C'était le seul gain net de la phase 1.

## D6 — Donner au réseau les cases attaquées (`attacks-909`)

**Problème** : avec `flipped-781`, le réseau plafonne vers 94 %. L'essai 023 montre que 52 % de positions en plus ne changent rien (93,7 %), et qu'il fait aussi peu d'erreurs à l'entraînement qu'en validation : il n'arrive plus à apprendre. Son erreur principale : confondre échec et mat.

| Alternative | Pour | Contre |
|---|---|---|
| Encore plus de données | Simple | **Testé** : aucun gain (023) |
| Réseau plus large (1024-512) | Plus de capacité | 2,5 fois plus lent ; ne résout pas le manque d'information |
| Donner « le roi est en échec » ou « nombre de coups légaux » | Gain énorme | **Refusé** : c'est donner la réponse ; le réseau ne ferait plus le travail |
| **Ajouter 128 entrées : cases attaquées par chaque camp** | C'est ce qu'un joueur « voit » ; c'est l'information qui manque pour reconnaître un mat | Encodage 3 fois plus lent ; code de règles à écrire et vérifier |

**Justification** :
- Pour reconnaître un mat, il faut savoir si le roi a une case libre non attaquée. Sans aide, le réseau devait reconstruire les attaques des fous, tours et dames, bloquées par les autres pièces.
- On lui donne les menaces, pas la réponse : il doit encore combiner la position du roi, les cases autour et les menaces.
- Le sujet laisse le choix des entrées libre (« Feel free to design your neural network as you like »).
- Le calcul est notre propre code (`analyzer/attacks.py`), vérifié contre une deuxième méthode sur 300 positions.

**Impact** :
- À réglage et données identiques : **92,7 % → 95,6 %** (024).
- Les erreurs « rien » / « échec » passent de 1 112 à 98.
- Avec plus de données ensuite : 96,1 % (025), 95,94 % sur le test.

## D7 — Type de réseau : perceptron multicouche 512-256

**Problème** : choisir la forme du réseau.

| Alternative | Contre |
|---|---|
| Pas de couche cachée | 57,8 % : le problème n'est pas linéaire (008) |
| Réseau à convolution (CNN) | Adapté aux grilles, mais convolution et rétropropagation sont à écrire à la main ; les attaques des fous et tours traversent tout l'échiquier, pas seulement le voisinage |
| Réseau plus profond (3-4 couches) | Pas de gain sur l'échantillon (60,6 %, 61,4 %, essai 008) ; plus lent |
| Plus large (1024-512) | 70,8 s par epoch contre 28,0 s, sans gain sur l'échantillon (007) |
| **Dense 512 → 256 → 3** | — |

**Justification** :
- Un perceptron multicouche suffit à approcher n'importe quelle fonction, et toutes ses parties sont vérifiables à la main (gradient numérique).
- La largeur 512-256 n'a aidé qu'avec beaucoup de données et des protections contre le surapprentissage : sur 40 000 positions, elle surapprenait.

**Impact** : 88,0 % → 92,7 % sur le jeu complet, en ajoutant 512-256, dropout et L2 (021).

## D8 — Format de sauvegarde `.nn`

**Problème** : sauvegarder un réseau pour le recharger plus tard. Le sujet demande de réfléchir à ce qui est vraiment nécessaire.

| Alternative | Contre |
|---|---|
| `pickle` (sauvegarde d'objets Python) | **Dangereux** : ouvrir un fichier piégé exécute du code ; lié aux noms des classes Python |
| JSON avec tous les poids | 600 000 nombres en texte : fichier énorme et lent ; perte de précision possible |
| Format binaire maison | Un lecteur et un écrivain à écrire et tester |
| **`.npz` numpy sans pickle** : JSON de description + tableaux binaires compressés | — |

**Justification** :
- La description (couches, activations, réglages, **encodage des entrées**) suffit à reconstruire le réseau. Les tableaux binaires gardent la précision exacte.
- Le chargement refuse pickle, vérifie la version, les formes et l'absence de NaN.
- L'écriture passe par un fichier temporaire, pour ne jamais abîmer un réseau existant.
- **Non sauvés** : les moments d'Adam, qui doubleraient la taille pour reprendre un entraînement exactement là où il s'était arrêté, ce dont nous n'avons pas besoin.

**Impact** :
- 2,9 Mo pour 598 019 paramètres.
- `my_torch_analyzer` sait comment encoder les positions juste en lisant le fichier.
- Un fichier abîmé donne un message clair et le code 84 (`tests/test_training.py`).

## D9 — Lutter contre le surapprentissage

**Problème** : le **surapprentissage**, c'est quand le réseau apprend par cœur ses exemples au lieu de la règle. La référence fait 100 % sur ses positions d'entraînement et 61 % sur des positions nouvelles (001, 009).

| Technique | Ce qu'elle fait | Impact mesuré |
|---|---|---|
| Validation séparée | Mesurer sur des positions jamais apprises | Indispensable pour voir le problème |
| **Arrêt anticipé** (patience 5) | S'arrête quand la validation ne progresse plus, garde la meilleure epoch | Arrêt à l'epoch 6 à 13 au lieu de 60, même score (010) |
| **Dropout** 0,2 | Éteint 20 % des neurones au hasard à l'entraînement | Remontée du coût de validation réduite (011) |
| **L2** 1e-4 | Garde les poids petits | Remontée réduite (012) |
| **Plus de données** | Plus difficile d'apprendre par cœur | +6 à 7 points par doublement (017) |
| Réseau plus petit | Moins de capacité | Écarté : moins bon sur le jeu complet |
| Poids des classes | Rééquilibrer | Aucun gain (014) |

**Choix** : les quatre techniques en gras, ensemble.

**Impact** : l'écart entre l'accuracy d'entraînement et celle de validation passe de **0,078** (référence) à **0,009** (021), puis **0,002** (025, réseau final). Les courbes d'entraînement et de validation restent collées (`docs/images/19_attacks_combined.png`).

## D10 — Générer des positions supplémentaires

**Problème** : le jeu officiel compte 572 451 positions d'entraînement, et l'essai 017 montre que chaque doublement des données faisait gagner 6 à 7 points.

| Alternative | Contre |
|---|---|
| Seulement le jeu officiel | Le score plafonne plus bas (92,7 % pour 021, 95,6 % pour 024) |
| Étiqueter avec une librairie d'échecs | Dépendance externe pour les étiquettes |
| **Parties Lichess (domaine public) + parties et plateaux aléatoires, étiquetés par nos propres règles** | Règles à écrire et à valider |

**Justification** :
- Nos règles (`scripts/chess_rules.py`) sont validées par les valeurs **perft** publiées. Perft compte toutes les parties possibles à une profondeur donnée : la moindre erreur de règle change le nombre.
- Les parties aléatoires apportent des positions qu'un humain ne joue pas.
- Les positions de la validation et du test officiels sont **exclues** de l'entraînement : le score reste mesuré uniquement sur des données officielles jamais vues.

**Impact** :
- Avec `flipped-781` : +1,2 point (022), puis plus rien (023, plafond).
- Avec `attacks-909` : +0,5 point (024 → 025).
- **Leçon** : plus de données n'aide que si le réseau voit l'information utile.

## D11 — Mesurer le score honnêtement

**Problème** : un score de 96 % ne veut rien dire si le réseau a déjà vu les positions de l'examen.

**Choix** :
1. **Doublons retirés** (7 460 lignes) avant le découpage : la même position ne peut pas être à la fois à l'entraînement et au test.
2. **Découpage stratifié 80 / 10 / 10**, seed 42. *Stratifié* veut dire que chaque partie garde les mêmes proportions de classes.
3. **La validation** sert à tout choisir (réglages, arrêt, réseau final).
4. **Le test** est évalué **une seule fois** par réseau final, après le choix. Son empreinte est gardée dans `test_used_once.txt`.

**Alternative écartée** : choisir d'après le test. Le score serait optimiste, car on aurait sélectionné le réseau qui a eu de la chance sur ces positions-là.

**Impact** : validation 96,10 %, test 95,94 %. L'écart est faible : le choix n'a presque pas gonflé le score.

## D12 — Calcul parallèle

**Problème** : générer 3,5 millions de positions et entraîner pendant des heures. Il faut utiliser les 16 cœurs, mais efficacement.

| Niveau | Comment | Mesure (`scripts/bench_parallel.py`) |
|---|---|---|
| Étiquetage des positions | `multiprocessing.Pool` : chaque partie est traitée par un processus | **5,6×** plus rapide sur 16 cœurs |
| Produits de matrices | Threads OpenBLAS (numpy) | **1,75×** au mieux (4 à 8 threads) ; **2,4× plus lent** avec 16 threads |
| Plusieurs essais à la fois | Processus créés par `fork`, qui partagent les données sans les recopier | Utilisé pour les essais de la phase 1 |

**Choix** : `my_torch` fixe le nombre de threads de numpy à **4 par défaut**. Une valeur déjà donnée dans l'environnement reste prioritaire.

**Justification** :
- Les matrices d'un batch (256 × 909 × 512) sont trop petites pour 16 threads : synchroniser les threads coûte plus que le calcul gagné.
- numpy prend tous les cœurs par défaut, donc nos entraînements tournaient dans la pire configuration.

**Impact** : une epoch sur 100 000 positions passe de 23,8 s à 6,0 s, et la prédiction de 100 000 lignes de 9,6 s à 7,3 s. Le détail et le graphique sont dans [BONUS.md](BONUS.md#calcul-parallèle).
