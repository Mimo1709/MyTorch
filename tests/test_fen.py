"""Traducteur d'échecs : lecture des FEN, encodage en 781 nombres, réponses et couleur."""

import unittest

import numpy as np

from analyzer.dataset import parse_lines
from analyzer.encoding import (CASTLING_INDEX, EN_PASSANT_INDEX, INPUT_SIZE, SIDE_INDEX,
                               active_indices, encode)
from analyzer.errors import AnalyzerError
from analyzer.fen import PIECES, parse_fen
from analyzer.labels import format_prediction, label_to_class, split_label

EXAMPLE = "8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def square(piece, rank, file):
    """Index d'une pièce sur une case notée comme aux échecs, ex. ('R', 6, 'a')."""
    return PIECES.index(piece) * 64 + (8 - rank) * 8 + "abcdefgh".index(file)


class FenTest(unittest.TestCase):
    def test_example_board(self):
        position = parse_fen(EXAMPLE.split())
        self.assertEqual(position.board[2][0], "R")
        self.assertEqual(position.board[2][3], "k")
        self.assertEqual(position.side, "b")
        self.assertIsNone(position.en_passant)

    def test_counters_are_optional(self):
        self.assertEqual(parse_fen(EXAMPLE.split()[:4]).side, "b")

    def test_invalid_fens(self):
        for fen in ["8/8/8/8/8/8/8 w - -",            # 7 rangées
                    "9/8/8/8/8/8/8/8 w - -",          # 9 cases
                    "8/8/8/8/8/8/8/7x w - -",         # pièce inconnue
                    "8/8/8/8/8/8/8/8 x - -",          # trait inconnu
                    "8/8/8/8/8/8/8/8 w KX -",         # roque invalide
                    "8/8/8/8/8/8/8/8 w - e5",         # prise en passant impossible
                    "8/8/8/8/8/8/8/8 w - - a 1",      # compteur invalide
                    "8/8/8/8/8/8/8/8"]:               # champs manquants
            with self.subTest(fen=fen), self.assertRaises(AnalyzerError):
                parse_fen(fen.split())


class EncodingTest(unittest.TestCase):
    def test_example_indices(self):
        expected = {square("R", 6, "a"), square("k", 6, "d"), square("r", 5, "e"),
                    square("p", 5, "g"), square("K", 3, "f"), square("P", 2, "f")}
        self.assertEqual(set(active_indices(parse_fen(EXAMPLE.split()))), expected)

    def test_side_castling_en_passant(self):
        position = parse_fen("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b Kq d3 0 1".split())
        indices = set(active_indices(position))
        self.assertNotIn(SIDE_INDEX, indices)
        self.assertIn(CASTLING_INDEX + 0, indices)
        self.assertNotIn(CASTLING_INDEX + 1, indices)
        self.assertIn(CASTLING_INDEX + 3, indices)
        self.assertIn(EN_PASSANT_INDEX + 3, indices)

    def test_matrix(self):
        X = encode([parse_fen(START.split()), parse_fen(EXAMPLE.split())])
        self.assertEqual(X.shape, (2, INPUT_SIZE))
        self.assertEqual(X.dtype, np.uint8)
        self.assertEqual(int(X[0].sum()), 32 + 1 + 4)
        self.assertEqual(int(X[1].sum()), 6)


class EncodingVariantsTest(unittest.TestCase):
    def test_flipped_is_the_view_of_the_side_to_move(self):
        # Même position avec les couleurs échangées : vue par le camp au trait, elle est identique.
        white = parse_fen("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR w Kq - 0 1".split())
        black = parse_fen("rnbqkbnr/ppp1pppp/8/3p4/8/8/PPPPPPPP/RNBQKBNR b Qk - 0 1".split())
        self.assertEqual(set(active_indices(white, "flipped-781")),
                         set(active_indices(black, "flipped-781")))

    def test_no_castling_size(self):
        position = parse_fen("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1".split())
        X = encode([position], "no-castling-769")
        self.assertEqual(X.shape, (1, 769))
        self.assertEqual(int(X.sum()), 32)

    def test_unknown_encoding(self):
        with self.assertRaises(AnalyzerError):
            encode([], "nope")


class LabelTest(unittest.TestCase):
    def test_split_label_levels(self):
        fen = EXAMPLE.split()
        self.assertEqual(split_label(fen + ["Check", "White"]), (fen, "Check White"))
        self.assertEqual(split_label(fen + ["Checkmate"]), (fen, "Checkmate"))
        self.assertEqual(split_label(fen + ["Nothing"]), (fen, "Nothing"))
        self.assertEqual(split_label(fen), (fen, None))

    def test_label_to_class(self):
        self.assertEqual(label_to_class("Nothing"), 0)
        self.assertEqual(label_to_class("Check Black"), 1)
        self.assertEqual(label_to_class("Checkmate"), 2)
        for label in ["Nothing White", "Check Red", "Mate"]:
            with self.subTest(label=label), self.assertRaises(AnalyzerError):
                label_to_class(label)

    def test_color_rule(self):
        self.assertEqual(format_prediction(1, "b"), "Check White")
        self.assertEqual(format_prediction(2, "w"), "Checkmate Black")
        self.assertEqual(format_prediction(0, "w"), "Nothing")


class FileTest(unittest.TestCase):
    def test_subject_example(self):
        lines = ["rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3\n",
                 START + "\n", "\n",
                 EXAMPLE + " Check White\n"]
        data = parse_lines(lines)
        self.assertEqual(data.X.shape, (3, INPUT_SIZE))
        self.assertEqual(data.y.tolist(), [-1, -1, 1])
        self.assertEqual(data.sides, ["w", "w", "b"])
        self.assertFalse(data.has_all_labels)

    def test_bad_line_reports_its_number(self):
        with self.assertRaisesRegex(AnalyzerError, "line 2"):
            parse_lines([START, "not a fen"])


if __name__ == "__main__":
    unittest.main()
