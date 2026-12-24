"""Initialisation des poids : tirage aléatoire dont l'écart-type dépend de la taille de la couche."""

from typing import Callable, Dict

import numpy as np

from my_torch.errors import MyTorchError


def he(n_in: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Var = 2 / n_in, adaptée à ReLU."""
    return rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))


def xavier(n_in: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Var = 2 / (n_in + n_out), adaptée à sigmoïde et tanh (aussi appelée Glorot)."""
    return rng.normal(0.0, np.sqrt(2.0 / (n_in + n_out)), (n_in, n_out))


def lecun(n_in: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Var = 1 / n_in."""
    return rng.normal(0.0, np.sqrt(1.0 / n_in), (n_in, n_out))


def naive(n_in: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Var = 1 quelle que soit la couche : sert de point de comparaison, à ne pas utiliser."""
    return rng.normal(0.0, 1.0, (n_in, n_out))


INITIALIZERS: Dict[str, Callable[[int, int, np.random.Generator], np.ndarray]] = {
    "he": he,
    "xavier": xavier,
    "lecun": lecun,
    "naive": naive,
}


def get_initializer(name: str) -> Callable[[int, int, np.random.Generator], np.ndarray]:
    try:
        return INITIALIZERS[name]
    except (KeyError, TypeError):
        expected = ", ".join(INITIALIZERS)
        raise MyTorchError(f"unknown initializer '{name}' (expected one of: {expected})") from None
