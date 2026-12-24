#!/usr/bin/env python3
"""Ajoute des positions générées à l'entraînement d'un jeu préparé, sans toucher à val ni à test.

Une position déjà présente dans la validation ou le test du jeu de base (ou à l'entraînement) est
écartée : la mesure reste faite sur des positions jamais vues, et seulement sur les données fournies.
"""

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from typing import Set

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from analyzer.labels import label_to_class, CLASSES, split_label  # noqa: E402


def keys_of(path: str) -> Set[str]:
    with open(path, encoding="utf-8") as file:
        return {" ".join(line.split()[:4]) for line in file}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="data/prepared", help="prepared dataset to extend")
    parser.add_argument("--extra", default="data/v2/train.txt", help="labelled positions to add")
    parser.add_argument("--out", default="data/combined")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in ("val", "test"):
        shutil.copyfile(os.path.join(args.base, f"{name}.txt"), os.path.join(args.out, f"{name}.txt"))
    seen = keys_of(os.path.join(args.base, "val.txt")) | keys_of(os.path.join(args.base, "test.txt"))
    excluded = len(seen)
    with open(os.path.join(args.base, "train.txt"), encoding="utf-8") as file:
        lines = [line for line in file if " ".join(line.split()[:4]) not in seen]
    base_size = len(lines)
    seen |= {" ".join(line.split()[:4]) for line in lines}
    rejected = 0
    with open(args.extra, encoding="utf-8") as file:
        for line in file:
            key = " ".join(line.split()[:4])
            if key in seen:
                rejected += 1
                continue
            seen.add(key)
            lines.append(line)
    random.Random(args.seed).shuffle(lines)
    with open(os.path.join(args.out, "train.txt"), "w", encoding="utf-8") as file:
        file.writelines(lines)
    counts = Counter(CLASSES[label_to_class(split_label(line.split())[1])] for line in lines)
    info = {"seed": args.seed, "base": args.base, "extra": args.extra, "base_train": base_size,
            "added": len(lines) - base_size, "rejected_duplicates": rejected,
            "protected_positions": excluded, "train": len(lines), "classes": dict(counts)}
    with open(os.path.join(args.out, "merge_info.json"), "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
