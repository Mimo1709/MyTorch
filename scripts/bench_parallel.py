#!/usr/bin/env python3
"""Mesure du calcul parallèle : temps selon le nombre de cœurs utilisés.

Deux niveaux, chacun lancé dans un processus neuf pour que le réglage du nombre de threads compte :
  blas      une epoch d'entraînement du réglage final (attacks-909, 512-256) sur N positions,
            avec OPENBLAS_NUM_THREADS = 1, 2, 4... : les produits de matrices se répartissent
            sur plusieurs cœurs
  labels    étiquetage de positions par nos règles d'échecs (scripts/generate_dataset.py),
            avec --jobs 1, 2, 4... processus : chaque partie est traitée par un cœur différent

  python3 scripts/bench_parallel.py --data data/prepared --out docs/parallel.json
  python3 scripts/bench_parallel.py --plot docs/parallel.json docs/images/22_parallel.png
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def blas_epoch(data: str, size: int) -> float:
    """Durée d'une epoch, sans compter la lecture et l'encodage des positions."""
    from analyzer.dataset import load_chess_file
    from my_torch.network import Network
    with open(os.path.join(ROOT, "configs", "025_attacks_combined_512.conf"), encoding="utf-8") as f:
        config = json.load(f)
    config["training"].update(epochs=1, patience=None)
    with open(os.path.join(data, "train.txt"), encoding="utf-8") as file:
        lines = [next(file) for _ in range(size)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as file:
        file.writelines(lines)
    try:
        chess = load_chess_file(file.name, require_labels=True, encoding="attacks-909")
    finally:
        os.remove(file.name)
    network = Network.from_config(config)
    start = time.perf_counter()
    network.train(chess.X, chess.y)
    return time.perf_counter() - start


def run_blas(data: str, size: int, threads: int) -> float:
    env = dict(os.environ, **{name: str(threads) for name in THREAD_VARIABLES})
    code = (f"import sys; sys.path.insert(0, {ROOT!r}); from scripts.bench_parallel import blas_epoch;"
            f" print(blas_epoch({data!r}, {size}))")
    result = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                            capture_output=True, text=True)
    return float(result.stdout.strip().splitlines()[-1])


def run_labels(games: int, jobs: int) -> float:
    env = dict(os.environ, **{name: "1" for name in THREAD_VARIABLES})
    with tempfile.TemporaryDirectory() as out:
        start = time.perf_counter()
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "generate_dataset.py"),
                        "--random-games", str(games), "--per-class", "1000", "--out", out,
                        "--jobs", str(jobs)], env=env, check=True, capture_output=True)
        return time.perf_counter() - start


def measure(args: argparse.Namespace) -> Dict[str, Any]:
    cores = [c for c in (1, 2, 4, 8, 16) if c <= (os.cpu_count() or 1)]
    results: Dict[str, Any] = {"cpu_count": os.cpu_count(), "cores": cores,
                               "blas": {"positions": args.size, "seconds": []},
                               "labels": {"random_games": args.games, "seconds": []}}
    for c in cores:
        results["blas"]["seconds"].append(run_blas(args.data, args.size, c))
        print(f"blas    {c:2d} threads  {results['blas']['seconds'][-1]:7.1f} s", flush=True)
    for c in cores:
        results["labels"]["seconds"].append(run_labels(args.games, c))
        print(f"labels  {c:2d} jobs     {results['labels']['seconds'][-1]:7.1f} s", flush=True)
    return results


def plot(path: str, out: str) -> None:
    from scripts import plot as style
    with open(path, encoding="utf-8") as file:
        results = json.load(file)
    cores: List[int] = results["cores"]
    figure, axis = style.new_figure("Accélération selon le nombre de cœurs")
    series = []
    names = []
    for key, name in (("blas", "Entraînement (threads OpenBLAS)"),
                      ("labels", "Étiquetage des positions (processus)")):
        seconds = results[key]["seconds"]
        series.append((cores, [seconds[0] / s for s in seconds]))
        names.append(name)
    series.append((cores, cores))
    names.append("Idéal (×nombre de cœurs)")
    style.plot_lines(axis, series, names)
    axis.lines[-1].set_linestyle("--")
    axis.set_xlabel("Cœurs utilisés", color=style.MUTED, fontsize=9)
    axis.set_ylabel("Accélération (temps sur 1 cœur / temps)", color=style.MUTED, fontsize=9)
    axis.set_xticks(cores)
    style.finish(figure, out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/prepared", help="directory holding train.txt")
    parser.add_argument("--size", type=int, default=50000, help="positions for the epoch")
    parser.add_argument("--games", type=int, default=400, help="random games to label")
    parser.add_argument("--out", default="docs/parallel.json")
    parser.add_argument("--plot", nargs=2, metavar=("JSON", "PNG"), help="only draw the figure")
    args = parser.parse_args()
    if args.plot:
        plot(*args.plot)
        return 0
    results = measure(args)
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
