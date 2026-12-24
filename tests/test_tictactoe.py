"""Morpion : le même module apprend l'état d'une grille, avec toutes les grilles atteignables."""

import unittest

import numpy as np

from my_torch.network import Network

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
NOTHING, WIN, DRAW = 0, 1, 2


def state_of(grid):
    if any(grid[a] and grid[a] == grid[b] == grid[c] for a, b, c in LINES):
        return WIN
    return DRAW if all(grid) else NOTHING


def reachable_grids():
    """Toutes les grilles qu'une vraie partie peut produire : on s'arrête dès qu'elle est finie."""
    seen = {}
    stack = [((0,) * 9, 1)]
    while stack:
        grid, player = stack.pop()
        if grid in seen:
            continue
        seen[grid] = state_of(grid)
        if seen[grid] == NOTHING:
            for i in range(9):
                if not grid[i]:
                    stack.append((grid[:i] + (player,) + grid[i + 1:], -player))
    return seen


def encode(grids):
    """Deux entrées par case : une pour X, une pour O."""
    array = np.array(grids)
    return np.concatenate([array == 1, array == -1], axis=1).astype(np.float64)


class TicTacToeTest(unittest.TestCase):
    def test_every_board_is_generated(self):
        self.assertEqual(len(reachable_grids()), 5478)

    def test_network_learns_game_state(self):
        boards = reachable_grids()
        X = encode(list(boards))
        y = np.array(list(boards.values()))
        net = Network.from_config({
            "seed": 0,
            "network": {"input_size": 18, "layers": [{"size": 64, "activation": "relu"},
                                                     {"size": 3, "activation": "softmax"}]},
            "training": {"optimizer": {"name": "adam", "learning_rate": 0.005},
                         "batch_size": 32, "epochs": 40},
        })
        net.train(X, y)
        self.assertGreaterEqual(net.evaluate(X, y)["accuracy"], 0.95)


if __name__ == "__main__":
    unittest.main()
