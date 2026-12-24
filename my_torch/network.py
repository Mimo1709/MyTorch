"""Réseau de neurones : création, passe avant, rétropropagation, entraînement, sauvegarde."""

import json
import os
import zipfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from my_torch.activations import Softmax
from my_torch.errors import MyTorchError
from my_torch.layers import Dense
from my_torch.losses import CrossEntropy, Loss, get_loss
from my_torch.optimizers import get_optimizer

DEFAULT_TRAINING = {
    "loss": "cross_entropy",
    "optimizer": {"name": "adam", "learning_rate": 0.001},
    "batch_size": 32,
    "epochs": 10,
    "shuffle": True,
    # Contre le surapprentissage et pour affiner la fin de l'entraînement :
    "l2": 0.0,                 # pénalité sur la taille des poids (pas des biais), dans le gradient
    "lr_schedule": None,       # {"type": "exponential", "factor": 0.95} ou
                               # {"type": "step", "factor": 0.5, "every": 5}
    "class_weights": None,     # "balanced" ou une liste : poids de chaque classe dans le gradient
    "patience": None,          # epochs sans progrès de val_loss avant l'arrêt (None : jamais)
    "min_delta": 1e-4,         # progrès minimal de val_loss pour compter comme une amélioration
    "validation_split": 0.0,   # part des données gardée pour la validation si aucune n'est donnée
}

FORMAT_VERSION = 1

# Taille des paquets en prédiction : limite la mémoire sans changer le résultat.
PREDICT_BATCH_SIZE = 4096


def _positive_int(value: Any, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise MyTorchError(f"{what} must be a positive integer, got {value!r}")
    return value


class Network:
    """Suite de couches denses. X a la forme (n, entrées) ; y contient les indices de classe (n,).

    Avec une seule sortie, le réseau fait une classification binaire (classe 1 si sortie ≥ 0,5).
    """

    def __init__(self, layers: List[Dense], training_config: Optional[Dict[str, Any]] = None,
                 rng: Optional[np.random.Generator] = None, seed: Optional[int] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        if not layers:
            raise MyTorchError("a network needs at least one layer")
        for previous, layer in zip(layers, layers[1:]):
            if previous.output_size != layer.input_size:
                raise MyTorchError(f"layer of size {previous.output_size} cannot feed "
                                   f"a layer expecting {layer.input_size} inputs")
        if layers[-1].dropout > 0.0:
            raise MyTorchError("the output layer cannot use dropout")
        self.layers = list(layers)
        self.training_config = {**DEFAULT_TRAINING, **(training_config or {})}
        self._check_training_config()
        self.seed = seed
        # Informations libres gardées dans le fichier (ex. encodage des entrées, noms des classes).
        self.metadata = dict(metadata or {})
        self.rng = np.random.default_rng(seed) if rng is None else rng

    @classmethod
    def from_config(cls, config: Dict[str, Any], seed: Optional[int] = None) -> "Network":
        """Crée un réseau vierge. config :
        {"seed": 42,
         "network": {"input_size": 781, "init": "he",
                     "layers": [{"size": 256, "activation": "relu", "dropout": 0.1}, ...]},
         "training": {"loss": ..., "optimizer": {...}, "batch_size": ..., "epochs": ...,
                      "l2": ..., "lr_schedule": {...}, "class_weights": ...,
                      "patience": ..., "min_delta": ..., "validation_split": ...}}
        """
        if not isinstance(config, dict) or not isinstance(config.get("network"), dict):
            raise MyTorchError("configuration must contain a 'network' object")
        network = config["network"]
        specs = network.get("layers")
        if not isinstance(specs, list) or not specs:
            raise MyTorchError("'network.layers' must be a non-empty list")
        seed = config.get("seed") if seed is None else seed
        rng = np.random.default_rng(seed)
        size = _positive_int(network.get("input_size"), "'network.input_size'")
        default_init = network.get("init", "he")
        layers = []
        for i, spec in enumerate(specs):
            if not isinstance(spec, dict):
                raise MyTorchError(f"layer {i} must be an object")
            out = _positive_int(spec.get("size"), f"size of layer {i}")
            layers.append(Dense(size, out, spec.get("activation", "relu"),
                                spec.get("init", default_init), rng, spec.get("dropout", 0.0)))
            size = out
        return cls(layers, config.get("training"), rng, seed, config.get("metadata"))

    def save(self, path: str) -> None:
        """Écrit l'architecture, les réglages et les poids. Le fichier final n'apparaît qu'une
        fois complet : une erreur en cours d'écriture ne détruit pas un réseau existant."""
        description = {
            "format": FORMAT_VERSION,
            "seed": self.seed,
            "input_size": self.input_size,
            "layers": [{"size": layer.output_size, "activation": layer.activation.name,
                        "init": layer.init, "dropout": layer.dropout} for layer in self.layers],
            "training": self.training_config,
            "metadata": self.metadata,
        }
        arrays = {"description": np.array(json.dumps(description))}
        for i, layer in enumerate(self.layers):
            arrays[f"weights_{i}"] = layer.weights
            arrays[f"biases_{i}"] = layer.biases
        temporary = f"{path}.tmp"
        try:
            with open(temporary, "wb") as file:
                np.savez_compressed(file, **arrays)
            os.replace(temporary, path)
        except OSError as error:
            raise MyTorchError(f"'{path}': cannot save network ({error})") from None

    @classmethod
    def load(cls, path: str) -> "Network":
        try:
            with open(path, "rb") as raw, np.load(raw, allow_pickle=False) as file:
                description = json.loads(str(file["description"]))
                if description["format"] != FORMAT_VERSION:
                    raise ValueError(f"unsupported format {description['format']}")
                config = {"seed": description["seed"], "training": description["training"],
                          "metadata": description.get("metadata"),
                          "network": {"input_size": description["input_size"],
                                      "layers": description["layers"]}}
                network = cls.from_config(config)
                for i, layer in enumerate(network.layers):
                    weights, biases = file[f"weights_{i}"], file[f"biases_{i}"]
                    if weights.shape != layer.weights.shape or biases.shape != layer.biases.shape:
                        raise ValueError(f"layer {i} has the wrong shape")
                    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(biases))):
                        raise ValueError(f"layer {i} contains invalid values")
                    layer.weights = weights.astype(np.float64)
                    layer.biases = biases.astype(np.float64)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError,
                zipfile.BadZipFile) as error:
            raise MyTorchError(f"'{path}': invalid network file ({error})") from None
        return network

    @property
    def input_size(self) -> int:
        return self.layers[0].input_size

    @property
    def output_size(self) -> int:
        return self.layers[-1].output_size

    def params(self) -> List[np.ndarray]:
        return [p for layer in self.layers for p in layer.params()]

    def grads(self) -> List[np.ndarray]:
        return [g for layer in self.layers for g in layer.grads()]

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Sorties du réseau, (n, n_sorties). Pour softmax, une probabilité par classe."""
        X = self._check_inputs(X)
        if len(X) == 0:
            return np.zeros((0, self.output_size))
        chunks = [self.forward(np.asarray(X[i:i + PREDICT_BATCH_SIZE], dtype=np.float64))
                  for i in range(0, len(X), PREDICT_BATCH_SIZE)]
        return np.concatenate(chunks)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Indice de la classe prédite pour chaque exemple, (n,)."""
        return self._classes(self.predict_proba(X))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Coût et taux de bonnes réponses sur (X, y), sans entraîner."""
        output = self.predict_proba(X)
        y = np.asarray(y)
        loss = self._loss()
        return {"loss": loss.value(output, self._targets(y)),
                "accuracy": float(np.mean(self._classes(output) == y))}

    def compute_gradients(self, X: np.ndarray, y: np.ndarray) -> float:
        """Passe avant + rétropropagation sur (X, y). Renvoie le coût ; les gradients
        sont rangés dans chaque couche (voir grads())."""
        X = np.asarray(self._check_inputs(X), dtype=np.float64)
        loss_value, _ = self._step_gradients(X, self._targets(np.asarray(y)), self._loss())
        return loss_value

    def train(self, X: np.ndarray, y: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None
              ) -> Dict[str, List[float]]:
        """Entraîne en mini-batch avec les réglages de training_config.

        Renvoie l'historique par epoch : loss, accuracy, learning_rate (et val_loss, val_accuracy
        s'il y a une validation). on_epoch(epoch, valeurs) est appelé à la fin de chaque epoch.

        Avec patience, l'entraînement s'arrête quand val_loss ne progresse plus et le réseau
        revient aux poids de sa meilleure epoch.
        """
        config = self.training_config
        loss = self._loss()
        optimizer = get_optimizer(config["optimizer"])
        batch_size = _positive_int(config["batch_size"], "'training.batch_size'")
        epochs = _positive_int(config["epochs"], "'training.epochs'")
        X = self._check_inputs(X)
        y = np.asarray(y)
        if len(X) != len(y):
            raise MyTorchError(f"got {len(X)} inputs but {len(y)} labels")
        if len(X) == 0:
            raise MyTorchError("cannot train on an empty dataset")
        has_val = X_val is not None and y_val is not None
        if not has_val and config["validation_split"] > 0.0:
            X, y, X_val, y_val = self._split_validation(X, y, config["validation_split"])
            has_val = True
        patience = config["patience"]
        if patience is not None and not has_val:
            raise MyTorchError("'training.patience' needs validation data")
        targets = self._targets(y)
        class_weights = self._class_weights(y)
        initial_rate = optimizer.learning_rate
        history = {"loss": [], "accuracy": [], "learning_rate": []}
        if has_val:
            history.update(val_loss=[], val_accuracy=[])
        params = self.params()
        best_loss = float("inf")
        best_params = None
        waited = 0
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(X)) if config["shuffle"] else np.arange(len(X))
            total_loss = 0.0
            correct = 0
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                batch = np.asarray(X[idx], dtype=np.float64)
                loss_value, output = self._step_gradients(batch, targets[idx], loss, class_weights)
                total_loss += loss_value * len(idx)
                correct += int(np.sum(self._classes(output) == y[idx]))
                optimizer.step(params, self.grads())
            # Scores d'entraînement : moyenne des batchs, mesurés pendant que les poids bougeaient.
            history["loss"].append(total_loss / len(X))
            history["accuracy"].append(correct / len(X))
            history["learning_rate"].append(optimizer.learning_rate)
            optimizer.learning_rate = initial_rate * self._rate_factor(epoch)
            if has_val:
                scores = self.evaluate(X_val, y_val)
                history["val_loss"].append(scores["loss"])
                history["val_accuracy"].append(scores["accuracy"])
            if on_epoch is not None:
                on_epoch(epoch, {key: values[-1] for key, values in history.items()})
            if patience is not None:
                if history["val_loss"][-1] < best_loss - config["min_delta"]:
                    best_loss = history["val_loss"][-1]
                    best_params = [p.copy() for p in params]
                    waited = 0
                else:
                    waited += 1
                    if waited >= patience:
                        break
        if best_params is not None:
            for param, best in zip(params, best_params):
                param[...] = best
        return history

    def _split_validation(self, X: np.ndarray, y: np.ndarray, fraction: float
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sépare au hasard une part des données, qui ne servira qu'à la validation."""
        order = self.rng.permutation(len(X))
        n_val = int(len(X) * fraction)
        if n_val < 1 or n_val >= len(X):
            raise MyTorchError(f"cannot keep {fraction} of {len(X)} examples for validation")
        val, kept = order[:n_val], order[n_val:]
        return X[kept], y[kept], X[val], y[val]

    def _rate_factor(self, epochs_done: int) -> float:
        """Part du pas d'apprentissage de départ à utiliser après epochs_done epochs."""
        schedule = self.training_config["lr_schedule"]
        if schedule is None:
            return 1.0
        if schedule["type"] == "step":
            return schedule["factor"] ** (epochs_done // schedule["every"])
        return schedule["factor"] ** epochs_done

    def _class_weights(self, y: np.ndarray) -> Optional[np.ndarray]:
        """Poids par classe, de moyenne 1 sur les exemples si "balanced" : une classe rare pèse
        autant au total qu'une classe fréquente."""
        setting = self.training_config["class_weights"]
        if setting is None:
            return None
        n_classes = max(self.output_size, 2)
        if setting == "balanced":
            counts = np.bincount(y, minlength=n_classes)
            return len(y) / (n_classes * np.maximum(counts, 1))
        if len(setting) != n_classes:
            raise MyTorchError(f"'training.class_weights' needs {n_classes} values")
        return np.asarray(setting, dtype=np.float64)

    def _step_gradients(self, batch: np.ndarray, target: np.ndarray, loss: Loss,
                        class_weights: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        """Passe avant puis rétropropagation. Renvoie le coût (sans poids des classes ni L2, pour
        rester comparable d'un essai à l'autre) et la sortie du réseau."""
        output = self.forward(batch, training=True)
        last = self.layers[-1]
        scale = 1.0
        if class_weights is not None:
            # Poids de la classe de chaque exemple : en sortie binaire, target vaut déjà 0 ou 1.
            classes = target[:, 0].astype(np.int64) if self.output_size == 1 else target.argmax(axis=1)
            scale = class_weights[classes].reshape(-1, 1)
        if isinstance(last.activation, Softmax) and isinstance(loss, CrossEntropy):
            # Softmax + cross-entropy : la dérivée par rapport à z se simplifie en ŷ - y.
            grad = last.backward(grad_z=scale * (output - target) / len(batch))
        else:
            grad = last.backward(grad_a=scale * loss.gradient(output, target))
        for layer in reversed(self.layers[:-1]):
            grad = layer.backward(grad_a=grad)
        l2 = self.training_config["l2"]
        if l2 > 0.0:
            for layer in self.layers:
                layer.grad_weights = layer.grad_weights + l2 * layer.weights
        return loss.value(output, target), output

    def _loss(self) -> Loss:
        loss = get_loss(self.training_config["loss"])
        if isinstance(loss, CrossEntropy) and (
                not isinstance(self.layers[-1].activation, Softmax) or self.output_size < 2):
            raise MyTorchError("cross_entropy needs a softmax output layer with at least 2 neurons")
        return loss

    def _check_training_config(self) -> None:
        config = self.training_config
        unknown = set(config) - set(DEFAULT_TRAINING)
        if unknown:
            raise MyTorchError(f"unknown training settings: {sorted(unknown)}")
        get_loss(config["loss"])
        get_optimizer(config["optimizer"])
        _positive_int(config["batch_size"], "'training.batch_size'")
        _positive_int(config["epochs"], "'training.epochs'")
        if config["patience"] is not None:
            _positive_int(config["patience"], "'training.patience'")
        for key, low, high in (("l2", 0.0, float("inf")), ("min_delta", 0.0, float("inf")),
                               ("validation_split", 0.0, 0.99)):
            value = config[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not low <= value <= high:
                raise MyTorchError(f"'training.{key}' must be between {low} and {high}, "
                                   f"got {value!r}")
        self._check_schedule(config["lr_schedule"])
        weights = config["class_weights"]
        if weights is not None and weights != "balanced" and (
                not isinstance(weights, list) or not all(
                    isinstance(w, (int, float)) and w >= 0 for w in weights)):
            raise MyTorchError(f"'training.class_weights' must be 'balanced' or a list, "
                               f"got {weights!r}")

    @staticmethod
    def _check_schedule(schedule: Any) -> None:
        if schedule is None:
            return
        if not isinstance(schedule, dict) or schedule.get("type") not in ("exponential", "step"):
            raise MyTorchError(f"invalid 'training.lr_schedule': {schedule!r}")
        factor = schedule.get("factor")
        if not isinstance(factor, (int, float)) or not 0.0 < factor <= 1.0:
            raise MyTorchError(f"'training.lr_schedule.factor' must be in ]0, 1], got {factor!r}")
        if schedule["type"] == "step":
            _positive_int(schedule.get("every"), "'training.lr_schedule.every'")

    def _check_inputs(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise MyTorchError(f"expected inputs of shape (n, {self.input_size}), got {X.shape}")
        return X

    def _targets(self, y: np.ndarray) -> np.ndarray:
        """Indices de classe → cibles du réseau : one-hot, ou colonne de 0/1 en binaire."""
        n_classes = max(self.output_size, 2)
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or (
                len(y) and (y.min() < 0 or y.max() >= n_classes)):
            raise MyTorchError(f"labels must be integers between 0 and {n_classes - 1}")
        if self.output_size == 1:
            return y.reshape(-1, 1).astype(np.float64)
        return np.eye(self.output_size)[y]

    def _classes(self, output: np.ndarray) -> np.ndarray:
        if self.output_size == 1:
            return (output[:, 0] >= 0.5).astype(np.int64)
        return output.argmax(axis=1)
