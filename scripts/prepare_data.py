#!/usr/bin/env python3
"""Prépare le dataset fourni : lit data/raw/<dossier>/<fichier>.txt, retire les doublons, sépare.

Sorties (dans --out, par défaut data/prepared, ou data/prepared_<N> avec --sample N) :
  train / val / test en .txt (format du sujet) et .npz (X, y, sides, origin)
  split_info.json : graine, tailles, classes par jeu, doublons et contradictions retirés

Le dédoublonnage se fait avant la séparation : une même position ne peut pas se retrouver à la
fois à l'entraînement et au test. La séparation est stratifiée : mêmes proportions partout.
"""

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from analyzer.dataset import parse_lines  # noqa: E402
from analyzer.errors import AnalyzerError  # noqa: E402
from analyzer.labels import CLASSES, label_to_class, split_label  # noqa: E402

FOLDER_CLASSES = {name.lower(): name for name in CLASSES}
Row = Tuple[str, int, str]


def read_rows(raw_dir: str) -> Tuple[Dict[str, Row], Dict[str, int]]:
    """Positions uniques : clé (placement, trait, roques, en passant) → (ligne, classe, origine)."""
    rows: Dict[str, Row] = {}
    contradicted = set()
    stats = {"lines": 0, "duplicates": 0}
    paths = sorted(glob.glob(os.path.join(raw_dir, "*", "*.txt")))
    if not paths:
        raise AnalyzerError(f"'{raw_dir}': no <folder>/<file>.txt found")
    for path in paths:
        folder = os.path.basename(os.path.dirname(path)).lower()
        origin = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as file:
            for line in file:
                tokens = line.split()
                if not tokens:
                    continue
                stats["lines"] += 1
                fields, label = split_label(tokens)
                if label is None:
                    # Sans réponse sur la ligne, c'est le nom du dossier qui la donne.
                    if folder not in FOLDER_CLASSES:
                        raise AnalyzerError(f"{path}: line without expected output: {line.strip()}")
                    label = FOLDER_CLASSES[folder]
                category = label_to_class(label)
                key = " ".join(fields[:4])
                if key in rows:
                    stats["duplicates"] += 1
                    if rows[key][1] != category:
                        contradicted.add(key)
                    continue
                rows[key] = (" ".join(fields + [label]), category, origin)
    for key in contradicted:
        del rows[key]
    stats["contradictions_removed"] = len(contradicted)
    return rows, stats


def stratified_split(rows: List[Row], fractions: Tuple[float, float], rng: random.Random
                     ) -> Dict[str, List[Row]]:
    """train / val / test avec les mêmes proportions de classes, puis mélangés."""
    by_class: Dict[int, List[Row]] = {}
    for row in rows:
        by_class.setdefault(row[1], []).append(row)
    splits: Dict[str, List[Row]] = {"train": [], "val": [], "test": []}
    for group in by_class.values():
        rng.shuffle(group)
        n_val, n_test = int(len(group) * fractions[0]), int(len(group) * fractions[1])
        splits["val"] += group[:n_val]
        splits["test"] += group[n_val:n_val + n_test]
        splits["train"] += group[n_val + n_test:]
    for group in splits.values():
        rng.shuffle(group)
    return splits


def sample_rows(rows: List[Row], size: int, rng: random.Random) -> List[Row]:
    """Échantillon qui garde les proportions de classes."""
    by_class: Dict[int, List[Row]] = {}
    for row in rows:
        by_class.setdefault(row[1], []).append(row)
    kept: List[Row] = []
    for group in by_class.values():
        kept += rng.sample(group, min(len(group), round(size * len(group) / len(rows))))
    return kept


def write_split(directory: str, name: str, rows: List[Row]) -> None:
    lines = [row[0] for row in rows]
    with open(os.path.join(directory, f"{name}.txt"), "w", encoding="utf-8") as file:
        file.write("".join(line + "\n" for line in lines))
    data = parse_lines(lines, name)
    np.savez_compressed(os.path.join(directory, f"{name}.npz"), X=data.X, y=data.y,
                        sides=np.array(data.sides), origin=np.array([row[2] for row in rows]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", help="output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", type=int, help="keep only N positions, for quick experiments")
    parser.add_argument("--val", type=float, default=0.1, help="share of the validation set")
    parser.add_argument("--test", type=float, default=0.1, help="share of the test set")
    args = parser.parse_args()
    out = args.out or (f"data/prepared_{args.sample}" if args.sample else "data/prepared")
    rng = random.Random(args.seed)
    try:
        table, stats = read_rows(args.raw)
        rows = list(table.values())
        if args.sample:
            rows = sample_rows(rows, args.sample, rng)
        splits = stratified_split(rows, (args.val, args.test), rng)
        os.makedirs(out, exist_ok=True)
        info = {"seed": args.seed, **stats, "kept": len(rows), "sets": {}}
        for name, group in splits.items():
            write_split(out, name, group)
            counts = Counter(CLASSES[row[1]] for row in group)
            info["sets"][name] = {"size": len(group), "classes": dict(counts),
                                  "origins": dict(Counter(row[2] for row in group))}
    except (AnalyzerError, OSError) as error:
        print(f"prepare_data: {error}", file=sys.stderr)
        return 84
    with open(os.path.join(out, "split_info.json"), "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
