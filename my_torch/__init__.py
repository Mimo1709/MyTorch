"""my_torch : bibliothèque générique de réseaux de neurones (ne connaît rien aux échecs)."""

import os

# Threads utilisés par numpy (OpenBLAS) pour les produits de matrices. Mesuré par
# scripts/bench_parallel.py (docs/BONUS.md) : une epoch va 1,75 fois plus vite avec 4 threads
# qu'avec 1, mais 2,4 fois plus lentement avec les 16 threads qu'OpenBLAS prend par défaut, car nos
# matrices sont trop petites pour tant de threads. Ne compte que si my_torch est importé avant numpy ;
# une valeur déjà donnée dans l'environnement est respectée.
DEFAULT_THREADS = 4
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, str(min(DEFAULT_THREADS, os.cpu_count() or 1)))
