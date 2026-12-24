"""Recherche aléatoire d'hyperparamètres : plusieurs essais courts, classés sur la validation.

Le tirage aléatoire couvre mieux l'espace qu'une grille à budget égal : quand un seul réglage compte
vraiment, chaque essai en teste une valeur différente.
"""

import argparse
import json
import os
import random
import sys
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from scripts.train import run_parallel

SPACE = {
    "layers": [[256], [256, 128], [512, 256], [512, 256, 128], [1024, 512, 256]],
    "learning_rate": [0.0003, 0.001, 0.003],
    "batch_size": [64, 128, 256, 512],
    "dropout": [0.0, 0.1, 0.2],
    "l2": [0.0, 0.00001, 0.0001, 0.001],
    "decay": [1.0, 0.95, 0.9],
}


def sample_config(rng: random.Random, epochs: int, patience: int) -> Dict[str, Any]:
    picks = {key: rng.choice(values) for key, values in SPACE.items()}
    layers = [{"size": size, "activation": "relu", "dropout": picks["dropout"]}
              for size in picks["layers"]]
    return {
        "seed": 42,
        "network": {"input_size": 781, "init": "he",
                    "layers": layers + [{"size": 3, "activation": "softmax"}]},
        "training": {"loss": "cross_entropy",
                     "optimizer": {"name": "adam", "learning_rate": picks["learning_rate"]},
                     "batch_size": picks["batch_size"], "epochs": epochs, "patience": patience,
                     "l2": picks["l2"],
                     "lr_schedule": None if picks["decay"] == 1.0
                     else {"type": "exponential", "factor": picks["decay"]}},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--limit", type=int, help="use only the first N training positions")
    parser.add_argument("--prefix", default="018_search")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1, help="trials running at the same time")
    parser.add_argument("--data", default="data/prepared_50000", help="directory of the dataset")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    trials = [{"name": f"{args.prefix}_{i:02d}", "limit": args.limit,
               "config": sample_config(rng, args.epochs, args.patience),
               "reference": "001_baseline", "change": "random search"}
              for i in range(1, args.trials + 1)]
    results = []
    for trial, scores in zip(trials, run_parallel(trials, args.data, args.jobs)):
        config = trial["config"]
        schedule = config["training"]["lr_schedule"]
        results.append({"name": trial["name"], "macro_f1": scores["macro_f1"],
                        "accuracy": scores["accuracy"], "seconds": scores["seconds"],
                        "layers": [l["size"] for l in config["network"]["layers"][:-1]],
                        "learning_rate": config["training"]["optimizer"]["learning_rate"],
                        "batch_size": config["training"]["batch_size"],
                        "dropout": config["network"]["layers"][0]["dropout"],
                        "l2": config["training"]["l2"],
                        "lr_decay": schedule["factor"] if schedule else 1.0})
    results.sort(key=lambda row: -row["macro_f1"])
    os.makedirs("runs", exist_ok=True)
    with open(os.path.join("runs", f"{args.prefix}_results.json"), "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    for row in results:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
