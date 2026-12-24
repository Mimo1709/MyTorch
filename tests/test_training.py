"""Sauvegarde, régularisation, arrêt anticipé et programmes en ligne de commande."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from my_torch.errors import MyTorchError
from my_torch.layers import Dense
from my_torch.losses import get_loss
from my_torch.metrics import confusion_matrix, per_class_scores
from my_torch.network import Network
from my_torch.optimizers import FLUSH_EVERY, OPTIMIZERS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([0, 1, 1, 0])


def config(training=None, dropout=0.0, seed=0, input_size=2, outputs=2):
    return {"seed": seed,
            "network": {"input_size": input_size, "init": "xavier",
                        "layers": [{"size": 8, "activation": "tanh", "dropout": dropout},
                                   {"size": outputs, "activation": "softmax"}]},
            "training": training or {}}


class SaveLoadTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "net.nn")

    def test_round_trip(self):
        net = Network.from_config(config({"batch_size": 4, "l2": 0.001}, dropout=0.25))
        net.train(X, Y)
        net.save(self.path)
        loaded = Network.load(self.path)
        np.testing.assert_array_equal(loaded.predict_proba(X), net.predict_proba(X))
        self.assertEqual(loaded.training_config, net.training_config)
        self.assertEqual(loaded.layers[0].dropout, 0.25)
        self.assertEqual(loaded.layers[0].activation.name, "tanh")
        self.assertFalse(os.path.exists(self.path + ".tmp"))

    def test_metadata_is_kept(self):
        net = Network.from_config({**config(), "metadata": {"encoding": "onehot-781"}})
        net.save(self.path)
        self.assertEqual(Network.load(self.path).metadata, {"encoding": "onehot-781"})

    def test_unknown_format_version(self):
        Network.from_config(config()).save(self.path)
        with np.load(self.path, allow_pickle=False) as file:
            arrays = dict(file)
        description = json.loads(str(arrays["description"]))
        description["format"] = 999
        arrays["description"] = np.array(json.dumps(description))
        with open(self.path, "wb") as file:
            np.savez(file, **arrays)
        with self.assertRaises(MyTorchError):
            Network.load(self.path)

    def test_invalid_files(self):
        with open(self.path, "wb") as file:
            file.write(b"this is not a network")
        for path in (self.path, self.path + ".missing"):
            with self.subTest(path=path), self.assertRaises(MyTorchError):
                Network.load(path)

    def test_truncated_file(self):
        Network.from_config(config()).save(self.path)
        with open(self.path, "rb") as file:
            content = file.read()
        with open(self.path, "wb") as file:
            file.write(content[:len(content) // 2])
        with self.assertRaises(MyTorchError):
            Network.load(self.path)


class DropoutTest(unittest.TestCase):
    def test_prediction_is_deterministic(self):
        net = Network.from_config(config(dropout=0.5))
        np.testing.assert_array_equal(net.predict_proba(X), net.predict_proba(X))

    def test_training_mask_keeps_the_mean(self):
        layer = Dense(2, 2000, "linear", "xavier", np.random.default_rng(0), dropout=0.5)
        x = np.ones((50, 2))
        plain = layer.forward(x)
        masked = layer.forward(x, training=True)
        self.assertAlmostEqual(np.mean(np.abs(masked)) / np.mean(np.abs(plain)), 1.0, delta=0.05)
        self.assertGreater(np.mean(masked == 0.0), 0.4)

    def test_gradient_with_frozen_mask(self):
        # Même graine avant chaque passe : même masque, donc la dérivée numérique reste valable.
        net = Network.from_config(config({"loss": "cross_entropy"}, dropout=0.4))
        data = np.random.default_rng(1).normal(size=(6, 2))
        labels = np.array([0, 1, 1, 0, 1, 0])
        layer = net.layers[0]
        loss = get_loss("cross_entropy")

        def value():
            layer.rng = np.random.default_rng(7)
            return loss.value(net.forward(data, training=True), np.eye(2)[labels])

        layer.rng = np.random.default_rng(7)
        net.compute_gradients(data, labels)
        analytic = layer.grad_weights.copy()
        epsilon = 1e-6
        for index in np.ndindex(layer.weights.shape):
            original = layer.weights[index]
            layer.weights[index] = original + epsilon
            plus = value()
            layer.weights[index] = original - epsilon
            minus = value()
            layer.weights[index] = original
            self.assertAlmostEqual((plus - minus) / (2 * epsilon), analytic[index], delta=1e-6)

    def test_output_layer_refused(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(MyTorchError):
            Network([Dense(2, 2, "softmax", "xavier", rng, dropout=0.5)])


class TrainingOptionsTest(unittest.TestCase):
    def test_l2_shrinks_weights(self):
        norms = []
        for decay in (0.0, 0.5):
            net = Network.from_config(config({"batch_size": 4, "epochs": 300, "l2": decay,
                                              "optimizer": {"name": "adam", "learning_rate": 0.01}}))
            net.train(X, Y)
            norms.append(np.linalg.norm(net.layers[0].weights))
        self.assertLess(norms[1], norms[0])

    def test_lr_schedules(self):
        for schedule, expected in (({"type": "exponential", "factor": 0.5}, [0.8, 0.4, 0.2, 0.1]),
                                   ({"type": "step", "factor": 0.5, "every": 2},
                                    [0.8, 0.8, 0.4, 0.4])):
            net = Network.from_config(config({"batch_size": 4, "epochs": 4, "lr_schedule": schedule,
                                              "optimizer": {"name": "sgd", "learning_rate": 0.8}}))
            self.assertEqual(net.train(X, Y)["learning_rate"], expected)

    def test_l2_gradient_matches_numeric(self):
        net = Network.from_config(config({"l2": 0.3}))
        data = np.random.default_rng(1).normal(size=(6, 2))
        labels = np.array([0, 1, 1, 0, 1, 0])
        net.compute_gradients(data, labels)
        layer = net.layers[0]
        analytic = layer.grad_weights.copy()
        epsilon = 1e-6

        def value():
            penalty = sum(np.sum(l.weights ** 2) for l in net.layers)
            return net.evaluate(data, labels)["loss"] + 0.15 * penalty

        for index in np.ndindex(layer.weights.shape):
            original = layer.weights[index]
            layer.weights[index] = original + epsilon
            plus = value()
            layer.weights[index] = original - epsilon
            minus = value()
            layer.weights[index] = original
            self.assertAlmostEqual((plus - minus) / (2 * epsilon), analytic[index], delta=1e-6)

    def test_class_weights_favor_the_rare_class(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(600, 2))
        # Classe 1 rare et mélangée à la classe 0 : sans poids, le réseau la néglige.
        labels = (rng.random(600) < 0.1).astype(np.int64)
        recalls = []
        for weights in (None, "balanced"):
            net = Network.from_config(config({"batch_size": 32, "epochs": 30,
                                              "class_weights": weights}))
            net.train(data, labels)
            recalls.append(np.mean(net.predict(data)[labels == 1] == 1))
        self.assertGreater(recalls[1], recalls[0])

    def test_early_stopping_restores_best_weights(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(40, 2))
        labels = rng.integers(0, 2, 40)  # Hasard pur : la validation ne peut pas progresser durablement.
        net = Network.from_config(config({"batch_size": 4, "epochs": 500, "patience": 3, "optimizer":
                                          {"name": "adam", "learning_rate": 0.05}}))
        history = net.train(data[:20], labels[:20], data[20:], labels[20:])
        self.assertLess(len(history["loss"]), 500)
        self.assertAlmostEqual(net.evaluate(data[20:], labels[20:])["loss"], min(history["val_loss"]))

    def test_validation_split(self):
        net = Network.from_config(config({"batch_size": 8, "epochs": 2, "validation_split": 0.25}))
        history = net.train(np.tile(X, (10, 1)), np.tile(Y, 10))
        self.assertEqual(len(history["val_loss"]), 2)

    def test_patience_needs_validation(self):
        net = Network.from_config(config({"patience": 2}))
        with self.assertRaises(MyTorchError):
            net.train(X, Y)

    def test_invalid_settings(self):
        for training in ({"batch_size": 0}, {"typo": 1}, {"l2": -1.0}, {"class_weights": "nope"},
                         {"lr_schedule": {"type": "nope"}}, {"min_delta": -1.0},
                         {"lr_schedule": {"type": "step", "factor": 2.0, "every": 1}},
                         {"optimizer": {"name": "nope"}}, {"loss": "nope"}, {"patience": 0}):
            with self.subTest(training=training), self.assertRaises(MyTorchError):
                Network.from_config(config(training))


class TinyValuesTest(unittest.TestCase):
    def check(self, name, kwargs):
        optimizer = OPTIMIZERS[name](**kwargs)
        params = [np.array([1e-310, 1e-150, 0.5])]
        for _ in range(FLUSH_EVERY):
            optimizer.step(params, [np.zeros(3)])
        self.assertEqual(params[0][:2].tolist(), [0.0, 0.0])
        self.assertGreater(params[0][2], 0.0)

    def test_adam_and_sgd_flush_tiny_values(self):
        self.check("adam", {})
        self.check("sgd", {"momentum": 0.9})


class MetricsTest(unittest.TestCase):
    def test_scores(self):
        matrix = confusion_matrix([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], 3)
        self.assertEqual(matrix.tolist(), [[1, 1, 0], [0, 2, 0], [1, 0, 0]])
        scores = per_class_scores(matrix)
        self.assertAlmostEqual(scores[1]["precision"], 2 / 3)
        self.assertAlmostEqual(scores[1]["recall"], 1.0)
        self.assertEqual(scores[2]["f1"], 0.0)


class ProgramsTest(unittest.TestCase):
    """Les vrais exécutables, comme les lance la moulinette."""

    BOARDS = ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3 Checkmate Black\n"
              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing\n"
              "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1 Nothing\n"
              "rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3 Check White\n"
              "8/8/8/8/8/8/8/k1K5 w - - 0 1 Stalemate\n")

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dir = self.directory.name
        with open(os.path.join(self.dir, "small.conf"), "w", encoding="utf-8") as file:
            file.write('{"seed": 1, "network": {"input_size": 781, "layers": [{"size": 16}, '
                       '{"size": 3, "activation": "softmax"}]}, "training": {"batch_size": 2, '
                       '"epochs": 60, "optimizer": {"name": "adam", "learning_rate": 0.01}}}')
        with open(os.path.join(self.dir, "boards.txt"), "w", encoding="utf-8") as file:
            file.write(self.BOARDS)

    def run_program(self, name, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, name), *args], cwd=self.dir,
                              capture_output=True, text=True, check=False)

    def test_generate_train_predict(self):
        self.assertEqual(self.run_program("my_torch_generator", "small.conf", "2").returncode, 0)
        first = Network.load(os.path.join(self.dir, "small_1.nn"))
        second = Network.load(os.path.join(self.dir, "small_2.nn"))
        self.assertFalse(np.array_equal(first.layers[0].weights, second.layers[0].weights))
        result = self.run_program("my_torch_analyzer", "--train", "--save", "trained.nn",
                                  "--history", "h.csv", "small_1.nn", "boards.txt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "h.csv")))
        result = self.run_program("my_torch_analyzer", "--predict", "trained.nn", "boards.txt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ["Checkmate Black", "Nothing", "Nothing", "Check White", "Nothing"])
        # Sans --save, le réseau d'origine est remplacé.
        before = Network.load(os.path.join(self.dir, "small_2.nn")).layers[0].weights
        self.assertEqual(self.run_program("my_torch_analyzer", "--train", "small_2.nn",
                                          "boards.txt").returncode, 0)
        after = Network.load(os.path.join(self.dir, "small_2.nn")).layers[0].weights
        self.assertFalse(np.array_equal(before, after))

    def test_stdout_is_empty_in_train_mode_with_internal_validation(self):
        self.run_program("my_torch_generator", "small.conf", "1")
        with open(os.path.join(self.dir, "many.txt"), "w", encoding="utf-8") as file:
            file.write(self.BOARDS * 8)
        result = self.run_program("my_torch_analyzer", "--train", "--save", "out.nn",
                                  "--history", "h.csv", "small_1.nn", "many.txt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("val_loss", result.stderr)
        self.assertEqual(Network.load(os.path.join(self.dir, "out.nn")).metadata["classes"],
                         ["Nothing", "Check", "Checkmate"])

    def test_errors_exit_84_on_stderr(self):
        self.run_program("my_torch_generator", "small.conf", "1")
        with open(os.path.join(self.dir, "bad.txt"), "w", encoding="utf-8") as file:
            file.write("not a fen\n")
        with open(os.path.join(self.dir, "unlabelled.txt"), "w", encoding="utf-8") as file:
            file.write("8/8/8/8/8/8/8/k1K5 w - - 0 1\n")
        with open(os.path.join(self.dir, "bad.nn"), "w", encoding="utf-8") as file:
            file.write("garbage")
        for args in (["--predict", "small_1.nn", "bad.txt"],
                     ["--predict", "bad.nn", "boards.txt"],
                     ["--predict", "missing.nn", "boards.txt"],
                     ["--train", "small_1.nn", "unlabelled.txt"],
                     ["--train", "--save", "no/such/dir.nn", "small_1.nn", "boards.txt"]):
            with self.subTest(args=args):
                result = self.run_program("my_torch_analyzer", *args)
                self.assertEqual(result.returncode, 84)
                self.assertEqual(result.stdout, "")
                self.assertNotEqual(result.stderr, "")

    def test_wrong_network_shape(self):
        Network.from_config(config()).save(os.path.join(self.dir, "xor.nn"))
        result = self.run_program("my_torch_analyzer", "--predict", "xor.nn", "boards.txt")
        self.assertEqual(result.returncode, 84)

    def test_generator_errors(self):
        for args in (["small.conf"], ["small.conf", "0"], ["missing.conf", "1"]):
            with self.subTest(args=args):
                self.assertEqual(self.run_program("my_torch_generator", *args).returncode, 84)

    def test_closed_pipe_is_not_an_error(self):
        self.run_program("my_torch_generator", "small.conf", "1")
        with open(os.path.join(self.dir, "many.txt"), "w", encoding="utf-8") as file:
            file.write("8/8/8/8/8/8/8/k1K5 w - - 0 1\n" * 50000)
        command = (f"{sys.executable} {os.path.join(ROOT, 'my_torch_analyzer')} --predict small_1.nn "
                   "many.txt | head -n 1; exit ${PIPESTATUS[0]}")
        result = subprocess.run(["bash", "-c", command], cwd=self.dir, capture_output=True,
                                text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
