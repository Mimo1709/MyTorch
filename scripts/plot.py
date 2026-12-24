"""Graphiques des benchmarks (PNG pour la documentation), à partir des fichiers de runs/.

  python3 scripts/plot.py curves OUT.png TITLE METRIC NOM=runs/essai/history.csv ...
  python3 scripts/plot.py overfit OUT.png TITLE runs/essai/history.csv
  python3 scripts/plot.py learning OUT.png TITLE runs/essai/history.csv
  python3 scripts/plot.py confusion OUT.png TITLE scores.json
  python3 scripts/plot.py search OUT.png TITLE runs/search_results.json
"""

import csv
import json
import sys
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e7e6e2"
# Ordre fixe, jamais recyclé : validé pour le daltonisme par paires voisines.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL_LIGHT = "#eef4fc"
SEQUENTIAL_DARK = "#17467f"
METRIC_NAMES = {"val_loss": "Coût sur la validation", "val_accuracy": "Accuracy sur la validation",
                "loss": "Coût à l'entraînement", "accuracy": "Accuracy à l'entraînement"}


def read_history(path: str) -> Dict[str, List[float]]:
    with open(path, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


def new_figure(title: str, width: float = 8.0, height: float = 4.6):
    figure, axis = plt.subplots(figsize=(width, height), dpi=150, facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    axis.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=12)
    axis.tick_params(colors=MUTED, length=0, labelsize=9)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    return figure, axis


def finish(figure, path: str) -> None:
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def plot_lines(axis, epochs_and_values, names) -> None:
    for i, ((epochs, values), name) in enumerate(zip(epochs_and_values, names)):
        axis.plot(epochs, values, color=SERIES[i], linewidth=2, marker="o", markersize=4,
                  markeredgecolor=SURFACE, markeredgewidth=1, label=name)
    legend = axis.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    legend.set_draggable(False)
    axis.set_xlabel("Epoch", color=MUTED, fontsize=9)
    axis.xaxis.get_major_locator().set_params(integer=True)


def curves(out: str, title: str, metric: str, runs: List[str]) -> None:
    figure, axis = new_figure(title)
    series = []
    names = []
    for run in runs:
        name, path = run.split("=", 1)
        history = read_history(path)
        series.append((history["epoch"], history[metric]))
        names.append(name)
    plot_lines(axis, series, names)
    axis.set_ylabel(METRIC_NAMES.get(metric, metric), color=MUTED, fontsize=9)
    finish(figure, out)


def overfit(out: str, title: str, path: str) -> None:
    """Entraînement et validation sur le même axe : l'écart montre le surapprentissage."""
    history = read_history(path)
    figure, axis = new_figure(title)
    plot_lines(axis, [(history["epoch"], history["loss"]), (history["epoch"], history["val_loss"])],
               ["Entraînement", "Validation"])
    axis.set_ylabel("Coût (cross-entropy)", color=MUTED, fontsize=9)
    finish(figure, out)


def learning_curves(out: str, title: str, path: str) -> None:
    """Coût et accuracy, entraînement et validation : deux graphiques côte à côte."""
    history = read_history(path)
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=150, facecolor=SURFACE)
    figure.suptitle(title, x=0.02, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    for axis, metric, label in ((axes[0], "loss", "Coût (cross-entropy)"),
                                (axes[1], "accuracy", "Accuracy")):
        axis.set_facecolor(SURFACE)
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        plot_lines(axis, [(history["epoch"], history[metric]),
                          (history["epoch"], history[f"val_{metric}"])],
                   ["Entraînement", "Validation"])
        axis.set_ylabel(label, color=MUTED, fontsize=9)
    finish(figure, out)


def confusion(out: str, title: str, path: str) -> None:
    with open(path, encoding="utf-8") as file:
        scores = json.load(file)
    names = list(scores["per_class"])
    matrix = scores["confusion"]
    figure, axis = new_figure(title, 5.6, 4.6)
    axis.grid(False)
    axis.spines["bottom"].set_visible(False)
    colormap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "share", [SEQUENTIAL_LIGHT, SEQUENTIAL_DARK])
    # Couleur = part de la ligne : reste lisible quand les classes sont très inégales.
    shares = [[value / max(sum(row), 1) for value in row] for row in matrix]
    axis.imshow(shares, cmap=colormap, vmin=0.0, vmax=1.0)
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            ink = "#ffffff" if shares[r][c] > 0.5 else TEXT
            axis.text(c, r, f"{shares[r][c]:.1%}\n{value:,}".replace(",", " "), ha="center",
                      va="center", color=ink, fontsize=10)
    axis.set_xticks(range(len(names)), names)
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("Prédiction", color=MUTED, fontsize=9)
    axis.set_ylabel("Réalité", color=MUTED, fontsize=9)
    finish(figure, out)


def search(out: str, title: str, path: str) -> None:
    """Essais classés du meilleur au moins bon : barres horizontales, réglages en clair."""
    with open(path, encoding="utf-8") as file:
        rows = json.load(file)
    figure, axis = new_figure(title, 9.0, max(3.0, 0.42 * len(rows) + 1.2))
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    positions = list(range(len(rows)))[::-1]
    axis.barh(positions, [row["macro_f1"] for row in rows], color=SERIES[0], height=0.62)
    labels = [f"{'-'.join(map(str, row['layers']))}  lr={row['learning_rate']}  "
              f"batch={row['batch_size']}  drop={row['dropout']}  l2={row['l2']}  "
              f"decay={row['lr_decay']}" for row in rows]
    axis.set_yticks(positions, labels, fontsize=8)
    for position, row in zip(positions, rows):
        axis.text(row["macro_f1"] + 0.005, position, f"{row['macro_f1']:.3f}", va="center",
                  color=TEXT, fontsize=8)
    axis.set_xlabel("Macro F1 sur la validation", color=MUTED, fontsize=9)
    axis.set_xlim(0, 0.75)
    finish(figure, out)


def main() -> int:
    if len(sys.argv) < 5 or sys.argv[1] not in ("curves", "overfit", "learning", "confusion", "search"):
        print(__doc__, file=sys.stderr)
        return 84
    command, out, title = sys.argv[1:4]
    if command == "curves":
        curves(out, title, sys.argv[4], sys.argv[5:])
    else:
        {"overfit": overfit, "learning": learning_curves, "confusion": confusion, "search": search}[command](out, title, sys.argv[4])
    return 0


if __name__ == "__main__":
    sys.exit(main())
