"""Test de gradient : la rétropropagation doit donner les mêmes gradients qu'une dérivée numérique."""

import unittest

import numpy as np

from my_torch.network import Network

EPSILON = 1e-6
TOLERANCE = 1e-6


def make_network(input_size, layers, loss, seed=0):
    return Network.from_config({
        "seed": seed,
        "network": {"input_size": input_size, "init": "xavier",
                    "layers": [{"size": size, "activation": act} for size, act in layers]},
        "training": {"loss": loss},
    })


def max_relative_error(net, X, y):
    """Compare chaque gradient de la rétropropagation à (Coût(p+ε) - Coût(p-ε)) / 2ε."""
    net.compute_gradients(X, y)
    analytic = [g.copy() for g in net.grads()]
    worst = 0.0
    for param, grad in zip(net.params(), analytic):
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + EPSILON
            loss_plus = net.evaluate(X, y)["loss"]
            param[index] = original - EPSILON
            loss_minus = net.evaluate(X, y)["loss"]
            param[index] = original
            numeric = (loss_plus - loss_minus) / (2 * EPSILON)
            error = abs(numeric - grad[index]) / max(1e-8, abs(numeric) + abs(grad[index]))
            worst = max(worst, error)
    return worst


class GradientCheckTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.X = rng.normal(size=(12, 4))
        self.y = rng.integers(0, 3, size=12)

    def check(self, layers, loss):
        net = make_network(4, layers, loss)
        self.assertLess(max_relative_error(net, self.X, self.y), TOLERANCE)

    def test_softmax_cross_entropy(self):
        self.check([(6, "tanh"), (5, "sigmoid"), (3, "softmax")], "cross_entropy")

    def test_relu(self):
        self.check([(7, "relu"), (3, "softmax")], "cross_entropy")

    def test_softmax_mse(self):
        # Passe par la dérivée générale de softmax (pas le raccourci avec la cross-entropy).
        self.check([(5, "tanh"), (3, "softmax")], "mse")

    def test_linear_mse(self):
        self.check([(5, "sigmoid"), (3, "linear")], "mse")

    def test_binary_output(self):
        y = (self.y > 0).astype(np.int64)
        net = make_network(4, [(5, "tanh"), (1, "sigmoid")], "mse")
        self.assertLess(max_relative_error(net, self.X, y), TOLERANCE)


if __name__ == "__main__":
    unittest.main()
