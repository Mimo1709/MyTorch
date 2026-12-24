"""Optimiseurs : utilisent les gradients pour mettre à jour les poids et les biais, sur place."""

from typing import Any, Dict, List

import numpy as np

from my_torch.errors import MyTorchError

# Sous ce seuil une valeur n'a plus d'effet, mais finirait « dénormale » : les calculs sur ces nombres
# sont une dizaine de fois plus lents. Avec L2, des poids inutilisés y arrivent après quelques epochs.
FLUSH_BELOW = 1e-100
FLUSH_EVERY = 100


class Optimizer:
    """Base : step(params, grads) modifie chaque tableau de params à partir de son gradient."""

    name = ""
    _steps = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        raise NotImplementedError

    def _flush_tiny(self, *groups: List[np.ndarray]) -> None:
        """Remet à 0, de temps en temps (toutes les FLUSH_EVERY mises à jour), les valeurs infimes."""
        self._steps += 1
        if self._steps % FLUSH_EVERY == 0:
            for group in groups:
                for array in group:
                    array[np.abs(array) < FLUSH_BELOW] = 0.0


class SGD(Optimizer):
    """Descente de gradient : p ← p - lr · g. Avec momentum, on garde une part de l'élan précédent."""

    name = "sgd"

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocities = None

    def step(self, params, grads):
        if self._velocities is None:
            self._velocities = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self._velocities):
            v *= self.momentum
            v -= self.learning_rate * g
            p += v
        self._flush_tiny(params, self._velocities)


class Adam(Optimizer):
    """Adam : chaque paramètre a son propre pas, adapté à la moyenne et à la taille de ses gradients."""

    name = "adam"

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9,
                 beta2: float = 0.999, epsilon: float = 1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._m = None
        self._v = None
        self._t = 0

    def step(self, params, grads):
        if self._m is None:
            self._m = [np.zeros_like(p) for p in params]
            self._v = [np.zeros_like(p) for p in params]
        self._t += 1
        # Correction du biais : m et v partent de 0 et sont sous-estimés au début.
        m_scale = 1.0 / (1.0 - self.beta1 ** self._t)
        v_scale = 1.0 / (1.0 - self.beta2 ** self._t)
        for p, g, m, v in zip(params, grads, self._m, self._v):
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p -= self.learning_rate * (m * m_scale) / (np.sqrt(v * v_scale) + self.epsilon)
        self._flush_tiny(params, self._m, self._v)


OPTIMIZERS = {cls.name: cls for cls in (SGD, Adam)}


def get_optimizer(config: Dict[str, Any]) -> Optimizer:
    """config : {"name": "adam", "learning_rate": 0.001, ...}."""
    if not isinstance(config, dict) or "name" not in config:
        raise MyTorchError("optimizer settings must be an object with a 'name'")
    settings = dict(config)
    name = settings.pop("name")
    if name not in OPTIMIZERS:
        expected = ", ".join(OPTIMIZERS)
        raise MyTorchError(f"unknown optimizer '{name}' (expected one of: {expected})")
    try:
        return OPTIMIZERS[name](**settings)
    except TypeError:
        raise MyTorchError(f"invalid settings for optimizer '{name}': {sorted(settings)}") from None
