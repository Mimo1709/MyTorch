"""Cases attaquées (analyzer/attacks.py) et encodage attacks-909 qui les donne au réseau."""

import random
import unittest

from analyzer.attacks import attacked_squares, is_attacked
from analyzer.encoding import OWN_ATTACKS_INDEX, THEIR_ATTACKS_INDEX, active_indices, encode
from analyzer.fen import parse_fen
from scripts.chess_rules import START_FEN, board_from_fen, legal_moves, play


def square(name):
    return (8 - int(name[1])) * 8 + "abcdefgh".index(name[0])


def squares_of(fen):
    return board_from_fen(fen).squares


def random_positions(count, seed=0):
    """Positions de vraies parties jouées au hasard : toutes les pièces y passent."""
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = board_from_fen(START_FEN)
        for _ in range(rng.randint(1, 80)):
            moves = legal_moves(board)
            if not moves:
                break
            board = play(board, rng.choice(moves))
            boards.append(board)
    return boards[:count]


class AttackedSquaresTest(unittest.TestCase):
    def test_same_as_is_attacked(self):
        # Deux calculs indépendants : en partant des pièces, et case par case.
        for board in random_positions(300):
            for white in (True, False):
                expected = {s for s in range(64) if is_attacked(board.squares, s, white)}
                self.assertEqual(attacked_squares(board.squares, white), expected)

    def test_start_position(self):
        # Au départ, les blancs attaquent toute la 3e rangée, et défendent leurs pièces sauf les tours.
        attacked = attacked_squares(squares_of(START_FEN), True)
        self.assertTrue({square(f + "3") for f in "abcdefgh"} <= attacked)
        self.assertNotIn(square("a1"), attacked)
        self.assertNotIn(square("h1"), attacked)
        self.assertNotIn(square("e4"), attacked)
        self.assertEqual(len(attacked), 22)

    def test_rook_stops_at_first_piece(self):
        squares = squares_of("4k3/8/8/8/R2p3P/8/8/4K3 w - - 0 1")
        attacked = attacked_squares(squares, True)
        self.assertIn(square("d4"), attacked)
        self.assertNotIn(square("e4"), attacked)
        self.assertIn(square("a8"), attacked)

    def test_pawn_directions(self):
        squares = squares_of("4k3/8/8/3p4/8/8/3P4/4K3 w - - 0 1")
        white = attacked_squares(squares, True)
        black = attacked_squares(squares, False)
        self.assertTrue({square("c3"), square("e3")} <= white)
        self.assertNotIn(square("d3"), white)
        self.assertTrue({square("c4"), square("e4")} <= black)


class AttacksEncodingTest(unittest.TestCase):
    def test_size_and_pieces(self):
        position = parse_fen(START_FEN.split())
        X = encode([position], "attacks-909")
        self.assertEqual(X.shape, (1, 909))
        self.assertEqual(set(active_indices(position, "flipped-781")),
                         {i for i in active_indices(position, "attacks-909") if i < 781})

    def test_attack_blocks(self):
        # Mat du berger : la dame en f7 attaque le roi noir, le fou c4 la protège.
        fen = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
        indices = set(active_indices(parse_fen(fen.split()), "attacks-909"))
        # Vu par les noirs (au trait) : le plateau est retourné, e8 devient e1 et f7 devient f2.
        self.assertIn(THEIR_ATTACKS_INDEX + square("e1"), indices)
        self.assertIn(THEIR_ATTACKS_INDEX + square("f2"), indices)
        self.assertIn(OWN_ATTACKS_INDEX + square("f2"), indices)

    def test_same_view_for_both_colors(self):
        white = parse_fen("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR w Kq - 0 1".split())
        black = parse_fen("rnbqkbnr/ppp1pppp/8/3p4/8/8/PPPPPPPP/RNBQKBNR b Qk - 0 1".split())
        self.assertEqual(set(active_indices(white, "attacks-909")),
                         set(active_indices(black, "attacks-909")))


if __name__ == "__main__":
    unittest.main()
