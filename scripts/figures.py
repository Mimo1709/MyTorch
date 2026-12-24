#!/usr/bin/env python3
"""Tous les graphiques de docs/images/, à partir de runs/ : python3 scripts/figures.py"""

import csv
import json
import os
import sys
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from scripts.plot import (MUTED, SERIES, SURFACE, confusion, curves, finish, learning_curves,  # noqa: E402
                          new_figure, overfit, search)

RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "docs", "images")


def output(name: str) -> str:
    return os.path.join(OUT, name + ".png")


def history(label: str, run: str) -> str:
    return f"{label}={os.path.join(RUNS, run, 'history.csv')}"


def read_summary() -> Dict[str, Dict[str, str]]:
    with open(os.path.join(RUNS, "summary.csv"), encoding="utf-8") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def bars(name: str, title: str, labels: List[str], values: List[float], ylabel: str,
         fmt: str = "{:.1%}", highlight: int = -1) -> None:
    figure, axis = new_figure(title)
    colors = [SERIES[1] if i == highlight else SERIES[0] for i in range(len(values))]
    drawn = axis.bar(labels, values, color=colors, width=0.6)
    axis.bar_label(drawn, labels=[fmt.format(value) for value in values],
                   padding=3, color=MUTED, fontsize=9)
    axis.set_ylabel(ylabel, color=MUTED, fontsize=9)
    axis.margins(y=0.12)
    finish(figure, output(name))


def batch_size(summary) -> None:
    runs = [("32", "003_batch_32"), ("128", "003_batch_128"), ("256", "001_baseline"),
            ("512", "003_batch_512"), ("1024", "003_batch_1024")]
    labels = [label for label, _ in runs]
    bars("03_batch_accuracy", "Taille de batch : score (échantillon de 40 000 positions)", labels,
         [float(summary[run]["val_acc"]) for _, run in runs], "Accuracy sur la validation")
    bars("03_batch_time", "Taille de batch : temps par epoch", labels,
         [float(summary[run]["temps_epoch_s"]) for _, run in runs], "Secondes par epoch", "{:.1f} s")


def capacity(summary) -> None:
    runs = {"128-64": "007_width_128_64", "256-128": "001_baseline", "512-256": "007_width_512_256",
            "1024-512": "007_width_1024_512", "aucune": "008_depth_0", "256": "008_depth_1",
            "256-128-64": "008_depth_3", "512-256-128-64": "008_depth_4"}
    figure, axis = new_figure("Largeur et profondeur : score selon le nombre de paramètres")
    for i, (kind, names) in enumerate((("Largeur", list(runs)[:4]), ("Profondeur", list(runs)[4:]))):
        points = [(int(summary[runs[n]]["n_params"]), float(summary[runs[n]]["val_acc"]), n)
                  for n in names]
        axis.scatter([p[0] for p in points], [p[1] for p in points], s=60, color=SERIES[i],
                     edgecolor=SURFACE, linewidth=1, label=kind, zorder=3)
        for x, y, label in points:
            axis.annotate(label, (x, y), xytext=(6, 6), textcoords="offset points",
                          fontsize=8, color=MUTED)
    axis.set_xscale("log")
    axis.set_xlabel("Nombre de paramètres (échelle log)", color=MUTED, fontsize=9)
    axis.set_ylabel("Accuracy sur la validation", color=MUTED, fontsize=9)
    axis.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    finish(figure, output("07_capacity"))


def class_weights(summary) -> None:
    classes = ["Nothing", "Check", "Checkmate"]
    columns = ["recall_nothing", "recall_check", "recall_checkmate"]
    figure, axis = new_figure("Rappel par classe, avec et sans poids des classes")
    for i, (label, run) in enumerate((("Sans poids", "001_baseline"), ("Poids « balanced »", "014_class_weights"))):
        values = [float(summary[run][column]) for column in columns]
        drawn = axis.bar([x + (i - 0.5) * 0.36 for x in range(3)], values, width=0.34,
                         color=SERIES[i], label=label)
        axis.bar_label(drawn, labels=[f"{v:.1%}" for v in values], padding=3, color=MUTED, fontsize=9)
    axis.set_xticks(range(3), classes)
    axis.set_ylabel("Rappel sur la validation", color=MUTED, fontsize=9)
    axis.margins(y=0.12)
    axis.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    finish(figure, output("10_class_weights"))


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    summary = read_summary()
    with open(os.path.join(RUNS, "020_final", "test_scores.json"), encoding="utf-8") as file:
        test = json.load(file)

    learning_curves(output("01_reference"), "Référence 001 : apprentissage (40 000 positions)",
                    os.path.join(RUNS, "001_baseline", "history.csv"))
    curves(output("02_learning_rates"), "Learning rate : coût sur la validation", "val_loss",
           [history(label, run) for label, run in (
               ("0,01", "002_lr_0.01"), ("0,003", "002_lr_0.003"), ("0,001", "001_baseline"),
               ("0,0003", "002_lr_0.0003"), ("0,0001", "002_lr_0.0001"))])
    batch_size(summary)
    curves(output("04_optimizers"), "Optimiseurs : accuracy sur la validation", "val_accuracy",
           [history(label, run) for label, run in (
               ("SGD", "004_sgd"), ("SGD + momentum", "004_sgd_momentum"), ("Adam", "001_baseline"))])
    curves(output("05_inits"), "Initialisation : coût sur la validation", "val_loss",
           [history(label, run) for label, run in (
               ("He", "001_baseline"), ("Xavier", "005_init_xavier"), ("LeCun", "005_init_lecun"),
               ("Naïve", "005_init_naive"))])
    curves(output("06_activations"), "Activations cachées : accuracy sur la validation", "val_accuracy",
           [history(label, run) for label, run in (
               ("ReLU", "001_baseline"), ("tanh", "006_tanh"), ("Sigmoïde", "006_sigmoid"))])
    capacity(summary)
    overfit(output("08_overfitting"), "Essai 009 : 60 epochs sans protection, l'écart se creuse",
            os.path.join(RUNS, "009_long", "history.csv"))
    curves(output("08_protections"), "Protections contre le surapprentissage : coût sur la validation",
           "val_loss", [history(label, run) for label, run in (
               ("Sans protection", "009_long"), ("Arrêt anticipé (patience 5)", "010_patience_5"),
               ("Dropout 0,3", "011_dropout_0.3"), ("L2 1e-3", "012_l2_1e-3"))])
    confusion(output("09_confusion_final"), "Réseau final : confusion sur le jeu de test",
              os.path.join(RUNS, "020_final", "test_scores.json"))
    class_weights(summary)
    sizes = [("57 245", "017_size_010pct"), ("143 112", "017_size_025pct"),
             ("286 225", "017_size_050pct"), ("572 451", "017_size_100pct")]
    bars("11_dataset_size", "Réseau de référence : score selon la taille du jeu d'entraînement",
         [label for label, _ in sizes], [float(summary[run]["val_acc"]) for _, run in sizes],
         "Accuracy sur la validation officielle")
    search(output("12_search"), "Recherche aléatoire : les 20 configurations",
           os.path.join(RUNS, "018_search_results.json"))
    groups = test["by_pieces"]
    bars("13_by_pieces", "Réseau final : score sur le test selon le nombre de pièces",
         ["10 pièces ou moins", "11 à 20 pièces", "Plus de 20 pièces"],
         [row["accuracy"] for row in groups.values()], "Accuracy sur le test")
    steps = [("Référence", "017_size_100pct"), ("+ encodage\nretourné", "021_flipped"),
             ("+ 512-256,\ndropout, L2", "021_flipped_reg_512"), ("+ positions\nLichess", "022_combined_512")]
    bars("14_progression", "Du réseau de référence au réseau final",
         [label for label, _ in steps], [float(summary[run]["val_acc"]) for _, run in steps],
         "Accuracy sur la validation officielle", highlight=3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
