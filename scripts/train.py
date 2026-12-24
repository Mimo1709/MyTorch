#!/usr/bin/env python3
"""Un essai d'entraînement enregistré : réseau neuf, validation à part, tout gardé dans runs/NNN_nom/.

Contrairement à `my_torch_analyzer --train`, la validation vient d'un autre fichier, et chaque essai
laisse sa fiche : config.conf, meta.json, history.csv, scores.json, best.nn, last.nn et les courbes.
Une ligne s'ajoute aussi à runs/summary.csv.
"""

import argparse
import csv
import json
import multiprocessing
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

import my_torch  # noqa: E402,F401  (avant numpy : règle le nombre de threads)
import numpy as np  # noqa: E402

from analyzer.dataset import ChessData  # noqa: E402
from analyzer.encoding import ENCODING_NAME  # noqa: E402
from analyzer.labels import CLASSES  # noqa: E402
from my_torch.network import Network  # noqa: E402
from scripts.datasets import load_split  # noqa: E402
from scripts.evaluate import scores_of, write_scores  # noqa: E402

RUNS_DIR = "runs"
FIVE_CLASSES = ["Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black"]
SUMMARY_FIELDS = ["id", "date", "commit", "reference", "changement", "sample_size", "encodage",
                  "architecture", "activations", "init", "dropout", "optimizer", "learning_rate",
                  "lr_schedule", "batch_size", "epochs_faits", "best_epoch", "patience", "l2",
                  "class_weights", "n_params", "train_acc", "val_acc", "val_loss", "ecart_train_val", "macro_f1",
                  "recall_nothing", "recall_check", "recall_checkmate", "temps_epoch_s",
                  "temps_total_s"]


def next_run_id(runs_dir: str = RUNS_DIR) -> int:
    """Numéro suivant parmi les dossiers NNN_nom de runs/."""
    numbers = [int(match.group(1)) for match in
               (re.match(r"(\d{3})_", name) for name in
                (os.listdir(runs_dir) if os.path.isdir(runs_dir) else [])) if match]
    return max(numbers, default=0) + 1


def git_state() -> Dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain"))}


def machine_info() -> Dict[str, Any]:
    return {"host": platform.node(), "processor": platform.processor() or platform.machine(),
            "cores": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__}


def architecture_of(network: Network) -> Dict[str, Any]:
    return {"input_size": network.input_size,
            "layers": [layer.output_size for layer in network.layers],
            "activations": [layer.activation.name for layer in network.layers],
            "init": [layer.init for layer in network.layers],
            "dropout": [layer.dropout for layer in network.layers],
            "n_params": sum(int(param.size) for param in network.params())}


def append_summary(path: str, row: Dict[str, Any]) -> None:
    is_new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, SUMMARY_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def five_classes(data: ChessData) -> ChessData:
    """Essai où le réseau apprend aussi la couleur : celle-ci vient du trait, toujours respecté."""
    y = np.array([0 if c == 0 else 2 * c - 1 + (side == "w") for c, side in zip(data.y, data.sides)],
                 dtype=np.int64)
    return ChessData(data.X, y, data.sides)


def draw_figures(directory: str, name: str) -> None:
    """Les courbes sont un plus : sans matplotlib, l'essai reste valide."""
    try:
        from scripts import plot
    except ImportError:
        print(f"[{name}] matplotlib not available: no figures", file=sys.stderr)
        return
    plot.learning_curves(os.path.join(directory, "learning_curves.png"), f"Essai {name}",
                         os.path.join(directory, "history.csv"))
    plot.confusion(os.path.join(directory, "confusion.png"), f"Essai {name}",
                   os.path.join(directory, "scores.json"))


def run_trial(name: str, config: Dict[str, Any], train: ChessData, val: ChessData,
              runs_dir: str = RUNS_DIR, limit: Optional[int] = None,
              reference: str = "", change: str = "") -> Dict[str, Any]:
    """Entraîne et écrit la fiche complète de l'essai. Renvoie les scores sur la validation."""
    directory = os.path.join(runs_dir, name)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.conf"), "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    network = Network.from_config(config)
    network.metadata.setdefault("encoding", ENCODING_NAME)
    names = CLASSES
    if network.output_size == len(FIVE_CLASSES):
        names = FIVE_CLASSES
        train, val = five_classes(train), five_classes(val)
    network.metadata["classes"] = names
    X, y = (train.X, train.y) if limit is None else (train.X[:limit], train.y[:limit])
    start = time.perf_counter()
    last_path = os.path.join(directory, "last.nn")
    with open(os.path.join(directory, "history.csv"), "w", encoding="utf-8") as history:
        def on_epoch(epoch: int, scores: Dict[str, float]) -> None:
            if epoch == 1:
                history.write(",".join(["epoch", *scores, "seconds"]) + "\n")
            elapsed = time.perf_counter() - start
            values = [f"{value:.6g}" for value in scores.values()]
            history.write(",".join([str(epoch), *values, f"{elapsed:.1f}"]) + "\n")
            history.flush()
            network.save(last_path)
            print(f"[{name}] epoch {epoch}  loss={scores['loss']:.4f}  "
                  f"val_loss={scores['val_loss']:.4f}  val_accuracy={scores['val_accuracy']:.4f}  "
                  f"{elapsed:.0f}s", file=sys.stderr, flush=True)

        record = network.train(X, y, val.X, val.y, on_epoch)
    seconds = time.perf_counter() - start
    network.save(os.path.join(directory, "best.nn"))
    scores = scores_of(network, val, names)
    scores["seconds"] = round(seconds, 1)
    write_scores(os.path.join(directory, "scores.json"), scores)

    best = int(np.argmin(record["val_loss"]))
    settings = network.training_config
    architecture = architecture_of(network)
    state = git_state()
    meta = {"name": name, "date": datetime.now().isoformat(timespec="seconds"),
            "reference": reference, "change": change, **state, "machine": machine_info(),
            "data": {"train_size": len(y), "val_size": len(val.y),
                     "encoding": network.metadata["encoding"],
                     "train_classes": dict(zip(names, np.bincount(y, minlength=len(names)).tolist()))},
            "architecture": architecture, "epochs_done": len(record["loss"]),
            "best_epoch": best + 1, "seconds_total": round(seconds, 1)}
    with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2)
    per_class = scores["per_class"]
    append_summary(os.path.join(runs_dir, "summary.csv"), {
        "id": name, "date": meta["date"], "commit": state["commit"], "reference": reference,
        "changement": change, "sample_size": len(y), "encodage": network.metadata["encoding"],
        "architecture": "-".join(map(str, architecture["layers"])),
        "activations": "-".join(architecture["activations"]),
        "init": architecture["init"][0], "dropout": max(architecture["dropout"]),
        "optimizer": settings["optimizer"]["name"],
        "learning_rate": settings["optimizer"]["learning_rate"],
        "lr_schedule": json.dumps(settings["lr_schedule"]), "batch_size": settings["batch_size"],
        "epochs_faits": len(record["loss"]), "best_epoch": best + 1,
        "patience": settings["patience"], "l2": settings["l2"],
        "class_weights": settings["class_weights"],
        "n_params": architecture["n_params"], "train_acc": record["accuracy"][best],
        "val_acc": record["val_accuracy"][best], "val_loss": record["val_loss"][best],
        "ecart_train_val": record["accuracy"][best] - record["val_accuracy"][best],
        "macro_f1": scores["macro_f1"], "recall_nothing": per_class["Nothing"]["recall"],
        "recall_check": per_class.get("Check", {}).get("recall"),
        "recall_checkmate": per_class.get("Checkmate", {}).get("recall"),
        "temps_epoch_s": round(seconds / len(record["loss"]), 1), "temps_total_s": round(seconds, 1),
    })
    draw_figures(directory, name)
    return scores


SHARED_DATA: Dict[str, ChessData] = {}


def _run_shared(trial: Dict[str, Any]) -> Dict[str, Any]:
    encoding = trial["config"].get("metadata", {}).get("encoding", ENCODING_NAME)
    train, val = SHARED_DATA[f"train/{encoding}"], SHARED_DATA[f"val/{encoding}"]
    return run_trial(trial["name"], trial["config"], train, val, limit=trial.get("limit"),
                     reference=trial.get("reference", ""), change=trial.get("change", ""))


def run_parallel(trials: List[Dict[str, Any]], directory: str, jobs: int) -> List[Dict[str, Any]]:
    """Plusieurs essais à la fois. Les données sont chargées avant le fork et lues par les processus
    sans être recopiées. Régler OPENBLAS_NUM_THREADS pour ne pas dépasser le nombre de cœurs."""
    for encoding in {t["config"].get("metadata", {}).get("encoding", ENCODING_NAME) for t in trials}:
        for split in ("train", "val"):
            SHARED_DATA[f"{split}/{encoding}"] = load_split(directory, split, encoding)
    if jobs <= 1:
        return [_run_shared(trial) for trial in trials]
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        return pool.map(_run_shared, trials, chunksize=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="JSON configuration of the network")
    parser.add_argument("--name", required=True, help="name of the trial, after its number")
    parser.add_argument("--data", default="data/prepared", help="directory of the dataset")
    parser.add_argument("--sample", type=int, help="use only the first N training positions")
    parser.add_argument("--reference", default="", help="trial this one is compared to")
    parser.add_argument("--change", default="", help="the only thing changed from the reference")
    parser.add_argument("--export", help="copy the best network to this file")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = json.load(file)
    encoding = config.get("metadata", {}).get("encoding", ENCODING_NAME)
    train, val = load_split(args.data, "train", encoding), load_split(args.data, "val", encoding)
    name = f"{next_run_id():03d}_{args.name}"
    scores = run_trial(name, config, train, val, limit=args.sample, reference=args.reference,
                       change=args.change)
    print(json.dumps({"name": name, **scores}, indent=2))
    if args.export:
        shutil.copyfile(os.path.join(RUNS_DIR, name, "best.nn"), args.export)
    return 0


if __name__ == "__main__":
    sys.exit(main())
