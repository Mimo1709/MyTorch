"""Couche dense : chaque neurone est relié à toutes les sorties de la couche précédente."""

from typing import List, Optional

import numpy as np

from my_torch.activations import get_activation
from my_torch.errors import MyTorchError
from my_torch.initializers import get_initializer


class Dense:
    """z = x @ W + b, puis a = f(z). W a la forme (entrées, neurones), b la forme (neurones,).

    dropout : part des sorties éteintes au hasard à l'entraînement, jamais en prédiction.
    """

    def __init__(self, input_size: int, output_size: int, activation: str = "relu",
                 init: str = "he", rng: Optional[np.random.Generator] = None,
                 dropout: float = 0.0):
        for size in (input_size, output_size):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise MyTorchError(f"layer sizes must be positive integers, got {size!r}")
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) \
                or not 0.0 <= dropout < 1.0:
            raise MyTorchError(f"dropout must be between 0 (included) and 1, got {dropout!r}")
        rng = np.random.default_rng() if rng is None else rng
        self.rng = rng
        self.dropout = dropout
        self.activation = get_activation(activation)
        self.init = init
        self.weights = get_initializer(init)(input_size, output_size, rng)
        self.biases = np.zeros(output_size)
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_biases = np.zeros_like(self.biases)
        # Valeurs de la dernière passe avant, gardées pour la rétropropagation.
        self._x = None
        self._z = None
        self._a = None
        self._mask = None

    @property
    def input_size(self) -> int:
        return self.weights.shape[0]

    @property
    def output_size(self) -> int:
        return self.weights.shape[1]

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        self._x = x
        self._z = x @ self.weights + self.biases
        self._a = self.activation.forward(self._z)
        self._mask = None
        if training and self.dropout > 0.0:
            # Division par la part gardée : la sortie moyenne reste la même qu'en prédiction.
            keep = 1.0 - self.dropout
            self._mask = (self.rng.random(self._a.shape) < keep) / keep
            return self._a * self._mask
        return self._a

    def backward(self, grad_a: Optional[np.ndarray] = None,
                 grad_z: Optional[np.ndarray] = None) -> np.ndarray:
        """Reçoit dCoût/da (ou directement dCoût/dz), calcule les gradients de W et b,
        et renvoie dCoût/dx pour la couche précédente."""
        if grad_z is None:
            if self._mask is not None:
                grad_a = grad_a * self._mask
            grad_z = self.activation.backward(self._z, self._a, grad_a)
        self.grad_weights = self._x.T @ grad_z
        self.grad_biases = grad_z.sum(axis=0)
        return grad_z @ self.weights.T

    def params(self) -> List[np.ndarray]:
        return [self.weights, self.biases]

    def grads(self) -> List[np.ndarray]:
        return [self.grad_weights, self.grad_biases]
