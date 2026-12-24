"""Note un réseau sur un fichier étiqueté : scores globaux, par classe, et matrice de confusion."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from analyzer.cli import encoding_of
from analyzer.dataset import ChessData
from analyzer.labels import CLASSES
from my_torch.metrics import confusion_matrix, per_class_scores
from my_torch.network import Network
from scripts.datasets import load_any


PIECE_BUCKETS = (("10 pieces or less", 0, 10), ("11 to 20 pieces", 11, 20), ("more than 20", 21, 32))
PIECE_INPUTS = 768


def accuracy_where(mask: np.ndarray, predictions: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    count = int(mask.sum())
    return {"accuracy": float(np.mean(predictions[mask] == y[mask])) if count else None,
            "support": count}


def scores_of(network: Network, data: ChessData, names: Sequence[str] = tuple(CLASSES)
              ) -> Dict[str, Any]:
    predictions = network.predict(data.X)
    pieces = data.X[:, :PIECE_INPUTS].sum(axis=1)
    sides = np.asarray(data.sides)
    matrix = confusion_matrix(data.y, predictions, len(names))
    per_class = per_class_scores(matrix)
    return {
        "accuracy": float(np.mean(predictions == data.y)),
        # Moyenne des classes : un réseau qui répond toujours "Nothing" y est mal noté.
        "macro_f1": float(np.mean([scores["f1"] for scores in per_class])),
        "per_class": dict(zip(names, per_class)),
        "confusion": matrix.tolist(),
        "by_side": {side: accuracy_where(sides == side, predictions, data.y) for side in "wb"},
        "by_pieces": {name: accuracy_where((pieces >= low) & (pieces <= high), predictions, data.y)
                      for name, low, high in PIECE_BUCKETS},
    }


def write_scores(path: str, scores: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(scores, file, indent=2)


def describe(scores: Dict[str, Any]) -> List[str]:
    lines = [f"accuracy  {scores['accuracy']:.4f}", f"macro F1  {scores['macro_f1']:.4f}", "",
             f"{'':<10}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"]
    for name, row in scores["per_class"].items():
        lines.append(f"{name:<10}{row['precision']:>10.4f}{row['recall']:>10.4f}"
                     f"{row['f1']:>10.4f}{row['support']:>10}")
    lines += ["", "confusion (rows: truth, columns: prediction)",
              f"{'':<10}" + "".join(f"{name:>10}" for name in scores["per_class"])]
    for name, row in zip(scores["per_class"], scores["confusion"]):
        lines.append(f"{name:<10}" + "".join(f"{value:>10}" for value in row))
    lines += ["", "accuracy by group"]
    for group in (scores["by_side"], scores["by_pieces"]):
        for name, row in group.items():
            value = "-" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
            lines.append(f"{name:<20}{value:>10}{row['support']:>10}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("network", help="neural network file")
    parser.add_argument("chessfile", help="labelled positions: .txt or .npz file")
    parser.add_argument("--json", help="also write the scores to this file")
    args = parser.parse_args()
    network = Network.load(args.network)
    data = load_any(args.chessfile, encoding_of(network))
    scores = scores_of(network, data)
    print("\n".join(describe(scores)))
    if args.json:
        write_scores(args.json, scores)
    return 0


if __name__ == "__main__":
    sys.exit(main())
