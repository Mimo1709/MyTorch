"""Fonctions d'activation et leurs dérivées."""

import numpy as np

from my_torch.errors import MyTorchError


class Activation:
    """Base : forward calcule a = f(z), backward renvoie dCoût/dz à partir de dCoût/da."""

    name = ""

    def forward(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, z: np.ndarray, a: np.ndarray, grad_a: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Linear(Activation):
    """Identité : la sortie est la somme pondérée telle quelle."""

    name = "linear"

    def forward(self, z):
        return z

    def backward(self, z, a, grad_a):
        return grad_a


class ReLU(Activation):
    """max(0, z) : garde les valeurs positives, met les négatives à 0."""

    name = "relu"

    def forward(self, z):
        return np.maximum(z, 0.0)

    def backward(self, z, a, grad_a):
        return grad_a * (z > 0)


class Sigmoid(Activation):
    """1 / (1 + e^-z) : écrase z entre 0 et 1."""

    name = "sigmoid"

    def forward(self, z):
        # Forme stable : évite le dépassement de e^-z pour les grands z négatifs.
        return np.exp(-np.logaddexp(0.0, -z))

    def backward(self, z, a, grad_a):
        return grad_a * a * (1.0 - a)


class Tanh(Activation):
    """tanh(z) : écrase z entre -1 et 1."""

    name = "tanh"

    def forward(self, z):
        return np.tanh(z)

    def backward(self, z, a, grad_a):
        return grad_a * (1.0 - a * a)


class Softmax(Activation):
    """e^zᵢ / Σ e^zⱼ : transforme une ligne de scores en probabilités qui somment à 1."""

    name = "softmax"

    def forward(self, z):
        # On retire le max de chaque ligne : même résultat, sans dépassement de e^z.
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def backward(self, z, a, grad_a):
        # Produit par la jacobienne de softmax, ligne par ligne, sans la construire.
        return a * (grad_a - (grad_a * a).sum(axis=1, keepdims=True))


ACTIVATIONS = {cls.name: cls for cls in (Linear, ReLU, Sigmoid, Tanh, Softmax)}


def get_activation(name: str) -> Activation:
    try:
        return ACTIVATIONS[name]()
    except (KeyError, TypeError):
        expected = ", ".join(ACTIVATIONS)
        raise MyTorchError(f"unknown activation '{name}' (expected one of: {expected})") from None
