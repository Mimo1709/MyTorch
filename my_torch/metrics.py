"""Mesures d'un classifieur, au-delà du taux de bonnes réponses global."""

from typing import Dict, List

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """matrice[réalité, prédiction] = nombre d'exemples."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def per_class_scores(matrix: np.ndarray) -> List[Dict[str, float]]:
    """Pour chaque classe : precision (quand il l'annonce, a-t-il raison ?), recall (la trouve-t-il
    quand elle est là ?) et f1 (moyenne harmonique des deux)."""
    scores = []
    for i in range(len(matrix)):
        predicted, actual = matrix[:, i].sum(), matrix[i].sum()
        precision = matrix[i, i] / predicted if predicted else 0.0
        recall = matrix[i, i] / actual if actual else 0.0
        total = precision + recall
        scores.append({"precision": float(precision), "recall": float(recall),
                       "f1": float(2 * precision * recall / total) if total else 0.0,
                       "support": int(actual)})
    return scores
