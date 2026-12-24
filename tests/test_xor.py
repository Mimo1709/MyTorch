"""XOR : un réseau avec une couche cachée doit l'apprendre, un neurone seul en est incapable."""

import unittest

import numpy as np

from my_torch.network import Network

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([0, 1, 1, 0])


def train_xor(layers, seed):
    net = Network.from_config({
        "seed": seed,
        "network": {"input_size": 2, "init": "xavier",
                    "layers": [{"size": size, "activation": act} for size, act in layers]},
        "training": {"loss": "mse", "optimizer": {"name": "adam", "learning_rate": 0.05},
                     "batch_size": 4, "epochs": 2000},
    })
    net.train(X, Y)
    return net


class XorTest(unittest.TestCase):
    def test_hidden_layer_learns_xor(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                net = train_xor([(4, "tanh"), (1, "sigmoid")], seed)
                np.testing.assert_array_equal(net.predict(X), Y)

    def test_single_neuron_cannot_learn_xor(self):
        # Un neurone seul sépare les cas par une droite : au mieux 3 bonnes réponses sur 4.
        for seed in range(5):
            with self.subTest(seed=seed):
                net = train_xor([(1, "sigmoid")], seed)
                self.assertLess(np.sum(net.predict(X) == Y), 4)


if __name__ == "__main__":
    unittest.main()
