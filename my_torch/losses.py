"""Fonctions de coût : mesurent l'erreur du réseau, moyennée sur les exemples du batch."""

import numpy as np

from my_torch.errors import MyTorchError

# Plancher des probabilités avant le log, pour ne jamais calculer log(0).
EPSILON = 1e-12


class Loss:
    """Base : value renvoie le coût moyen, gradient renvoie dCoût/dsortie."""

    name = ""

    def value(self, output: np.ndarray, target: np.ndarray) -> float:
        raise NotImplementedError

    def gradient(self, output: np.ndarray, target: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class CrossEntropy(Loss):
    """-Σ yᵢ log ŷᵢ, pour une sortie softmax et des cibles one-hot."""

    name = "cross_entropy"

    def value(self, output, target):
        return float(-np.sum(target * np.log(np.clip(output, EPSILON, 1.0))) / len(output))

    def gradient(self, output, target):
        return -target / np.clip(output, EPSILON, 1.0) / len(output)


class MeanSquaredError(Loss):
    """Σ (ŷᵢ - yᵢ)² par exemple, moyennée sur le batch."""

    name = "mse"

    def value(self, output, target):
        return float(np.sum((output - target) ** 2) / len(output))

    def gradient(self, output, target):
        return 2.0 * (output - target) / len(output)


LOSSES = {cls.name: cls for cls in (CrossEntropy, MeanSquaredError)}


def get_loss(name: str) -> Loss:
    try:
        return LOSSES[name]()
    except (KeyError, TypeError):
        expected = ", ".join(LOSSES)
        raise MyTorchError(f"unknown loss '{name}' (expected one of: {expected})") from None
