#!/usr/bin/env python3
"""Les essais du plan d'expériences (docs/EXPERIMENTS.md) : chacun change un seul réglage de 001.

  python3 scripts/experiments.py --list
  python3 scripts/experiments.py --write-configs
  python3 scripts/experiments.py --data data/prepared_50000 --jobs 4 002 003
"""

import argparse
import copy
import json
import os
import sys
from typing import Any, Callable, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from scripts.train import run_parallel  # noqa: E402

REFERENCE_NAME = "001_baseline"
LONG_EPOCHS = 60
FULL_TRAIN_SIZE = 572451


def reference() -> Dict[str, Any]:
    with open(os.path.join(ROOT, "configs", "baseline.conf"), encoding="utf-8") as file:
        return json.load(file)


def hidden(*sizes: int, activation: str = "relu", dropout: float = 0.0) -> Callable:
    def change(config):
        config["network"]["layers"] = [
            {"size": size, "activation": activation, "dropout": dropout} for size in sizes
        ] + [{"size": config["network"]["layers"][-1]["size"], "activation": "softmax"}]
    return change


def training(**settings: Any) -> Callable:
    return lambda config: config["training"].update(settings)


def adam(rate: float) -> Callable:
    return training(optimizer={"name": "adam", "learning_rate": rate})


def init(name: str) -> Callable:
    return lambda config: config["network"].update(init=name)


def encoding(name: str, size: int) -> Callable:
    def change(config):
        config["network"]["input_size"] = size
        config["metadata"] = {"encoding": name}
    return change


def outputs(count: int) -> Callable:
    def change(config):
        config["network"]["layers"][-1]["size"] = count
    return change


def several(*changes: Callable) -> Callable:
    def change(config):
        for item in changes:
            item(config)
    return change


LONG = training(epochs=LONG_EPOCHS)

# Nom de l'essai → (ce qui change par rapport à 001, description pour le journal).
EXPERIMENTS: Dict[str, Any] = {
    "001_baseline": (None, "référence"),
    "002_lr_0.01": (adam(0.01), "learning rate 0.01"),
    "002_lr_0.003": (adam(0.003), "learning rate 0.003"),
    "002_lr_0.0003": (adam(0.0003), "learning rate 0.0003"),
    "002_lr_0.0001": (adam(0.0001), "learning rate 0.0001"),
    "003_batch_32": (training(batch_size=32), "batch 32"),
    "003_batch_128": (training(batch_size=128), "batch 128"),
    "003_batch_512": (training(batch_size=512), "batch 512"),
    "003_batch_1024": (training(batch_size=1024), "batch 1024"),
    "004_sgd": (training(optimizer={"name": "sgd", "learning_rate": 0.01}), "SGD"),
    "004_sgd_momentum": (training(optimizer={"name": "sgd", "learning_rate": 0.01, "momentum": 0.9}),
                         "SGD + momentum 0.9"),
    "005_init_xavier": (init("xavier"), "init Xavier"),
    "005_init_lecun": (init("lecun"), "init LeCun"),
    "005_init_naive": (init("naive"), "init aléatoire naïve"),
    "006_tanh": (hidden(256, 128, activation="tanh"), "couches cachées tanh"),
    "006_sigmoid": (hidden(256, 128, activation="sigmoid"), "couches cachées sigmoïde"),
    "007_width_128_64": (hidden(128, 64), "largeur 128-64"),
    "007_width_512_256": (hidden(512, 256), "largeur 512-256"),
    "007_width_1024_512": (hidden(1024, 512), "largeur 1024-512"),
    "008_depth_0": (hidden(), "aucune couche cachée"),
    "008_depth_1": (hidden(256), "1 couche cachée"),
    "008_depth_3": (hidden(256, 128, 64), "3 couches cachées"),
    "008_depth_4": (hidden(512, 256, 128, 64), "4 couches cachées"),
    "009_long": (LONG, "60 epochs sans protection"),
    "010_patience_3": (several(LONG, training(patience=3)), "60 epochs, patience 3"),
    "010_patience_5": (several(LONG, training(patience=5)), "60 epochs, patience 5"),
    "010_patience_10": (several(LONG, training(patience=10)), "60 epochs, patience 10"),
    "011_dropout_0.1": (several(LONG, hidden(256, 128, dropout=0.1)), "60 epochs, dropout 0.1"),
    "011_dropout_0.3": (several(LONG, hidden(256, 128, dropout=0.3)), "60 epochs, dropout 0.3"),
    "011_dropout_0.5": (several(LONG, hidden(256, 128, dropout=0.5)), "60 epochs, dropout 0.5"),
    "012_l2_1e-5": (several(LONG, training(l2=1e-5)), "60 epochs, L2 1e-5"),
    "012_l2_1e-4": (several(LONG, training(l2=1e-4)), "60 epochs, L2 1e-4"),
    "012_l2_1e-3": (several(LONG, training(l2=1e-3)), "60 epochs, L2 1e-3"),
    "013_lr_step": (training(lr_schedule={"type": "step", "factor": 0.5, "every": 5}),
                    "learning rate x0.5 toutes les 5 epochs"),
    "013_lr_exponential": (training(lr_schedule={"type": "exponential", "factor": 0.9}),
                           "learning rate x0.9 par epoch"),
    "014_class_weights": (training(class_weights="balanced"), "poids des classes équilibrés"),
    "015_encoding_flipped": (encoding("flipped-781", 781), "plateau vu par le camp au trait"),
    "015_encoding_no_castling": (encoding("no-castling-769", 769), "sans roques ni prise en passant"),
    "016_five_classes": (outputs(5), "5 sorties : le réseau apprend aussi la couleur"),
}
FLIPPED = encoding("flipped-781", 781)
PROTECTED = training(epochs=30, patience=5, l2=1e-4)
# Phase 2, sur le jeu complet : combinaisons qui s'appuient sur les résultats de la phase 1.
EXPERIMENTS.update({
    "021_flipped": (several(FLIPPED, training(epochs=30, patience=5)),
                    "encodage retourné, arrêt anticipé"),
    "021_flipped_reg_512": (several(FLIPPED, PROTECTED, hidden(512, 256, dropout=0.2)),
                            "encodage retourné, 512-256, dropout 0.2, L2 1e-4, arrêt anticipé"),
    "022_combined_512": (several(FLIPPED, PROTECTED, hidden(512, 256, dropout=0.2)),
                         "021_flipped_reg_512 avec les positions Lichess en plus"),
})
# Après l'essai 023 (plus de données n'aide plus) : changer ce que le réseau voit.
ATTACKS = encoding("attacks-909", 909)
EXPERIMENTS.update({
    "024_attacks_512": (several(ATTACKS, PROTECTED, hidden(512, 256, dropout=0.2)),
                        "021_flipped_reg_512 avec les cases attaquées en entrée"),
    "025_attacks_combined_512": (several(ATTACKS, PROTECTED, hidden(512, 256, dropout=0.2)),
                                 "024_attacks_512 sur les 3,48 M positions de l'essai 023"),
})
# Stabilité : même réglage que 021_flipped_reg_512 (seed 42), avec d'autres seeds.
for seed in (1, 2, 3):
    EXPERIMENTS[f"019_seed_{seed}"] = (
        several(FLIPPED, PROTECTED, hidden(512, 256, dropout=0.2),
                lambda config, seed=seed: config.update(seed=seed)),
        f"021_flipped_reg_512 avec la seed {seed}")
# Taille du dataset : même réglage, sur le jeu complet (--data data/prepared).
SIZE_EXPERIMENTS = {"017_size_010pct": 0.10, "017_size_025pct": 0.25,
                    "017_size_050pct": 0.50, "017_size_100pct": 1.00}


def build(name: str) -> Dict[str, Any]:
    config = reference()
    if name in SIZE_EXPERIMENTS:
        share = SIZE_EXPERIMENTS[name]
        return {"name": name, "config": config, "limit": int(FULL_TRAIN_SIZE * share),
                "reference": REFERENCE_NAME, "change": f"{share:.0%} du jeu d'entraînement"}
    change, description = EXPERIMENTS[name]
    if change is not None:
        change(config)
    return {"name": name, "config": copy.deepcopy(config), "limit": None,
            "reference": "" if name == REFERENCE_NAME else REFERENCE_NAME, "change": description}


def all_names() -> List[str]:
    return list(EXPERIMENTS) + list(SIZE_EXPERIMENTS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="trials or trial numbers (002, 003...)")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--data", default="data/prepared_50000", help="directory of the dataset")
    parser.add_argument("--list", action="store_true", help="print the trials and stop")
    parser.add_argument("--write-configs", action="store_true", help="write configs/<trial>.conf")
    args = parser.parse_args()
    if args.list:
        for name in all_names():
            print(name, "-", build(name)["change"])
        return 0
    if args.write_configs:
        for name in all_names():
            with open(os.path.join(ROOT, "configs", f"{name}.conf"), "w", encoding="utf-8") as file:
                json.dump(build(name)["config"], file, indent=2)
                file.write("\n")
        return 0
    names = [name for name in all_names()
             if not args.names or name in args.names or name[:3] in args.names]
    if not names:
        print("experiments: no matching trial", file=sys.stderr)
        return 84
    trials = [build(name) for name in names]
    results = run_parallel(trials, args.data, args.jobs)
    for name, scores in zip(names, results):
        print(name, json.dumps({key: scores[key] for key in ("accuracy", "macro_f1", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
