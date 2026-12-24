"""Règles d'échecs utilisées pour étiqueter les données : comparées à des valeurs de référence."""

import unittest

from scripts.chess_rules import (START_FEN, board_from_fen, board_to_fen, classify, flip_colors,
                               flip_files, parse_san, perft, play)


class PerftTest(unittest.TestCase):
    """Valeurs publiées (chessprogramming.org/Perft_Results), qui couvrent roques, prises en
    passant, promotions et clouages."""

    def check(self, fen, expected):
        for depth, count in enumerate(expected, start=1):
            with self.subTest(fen=fen, depth=depth):
                self.assertEqual(perft(board_from_fen(fen), depth), count)

    def test_start(self):
        self.check(START_FEN, [20, 400, 8902])

    def test_kiwipete(self):
        self.check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                   [48, 2039])

    def test_en_passant_pins(self):
        self.check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812])

    def test_promotions(self):
        self.check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264, 9467])

    def test_position_5(self):
        self.check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", [44, 1486])


class ClassifyTest(unittest.TestCase):
    def test_subject_examples(self):
        for fen, label in [
                ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", "Checkmate Black"),
                (START_FEN, "Nothing"),
                ("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1", "Nothing"),
                ("rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3", "Check White"),
                ("8/8/8/8/8/8/8/k1K5 w - - 0 1", "Nothing"),
                ("8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59", "Check White"),
                ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "Stalemate")]:
            with self.subTest(fen=fen):
                self.assertEqual(classify(board_from_fen(fen)), label)

    def test_en_passant_escapes_mate(self):
        # Le pion d4 donne échec au roi c5 et peut être pris en passant par e4.
        board = board_from_fen("8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1")
        self.assertEqual(classify(board), "Check White")


class FlipTest(unittest.TestCase):
    FENS = ["rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
            "rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3",
            "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1"]

    def test_flip_colors_swaps_the_winner(self):
        swap = {"White": "Black", "Black": "White"}
        for fen in self.FENS:
            words = classify(board_from_fen(fen)).split()
            flipped = classify(flip_colors(board_from_fen(fen))).split()
            self.assertEqual(flipped, [words[0], swap[words[1]]])

    def test_flip_files_keeps_the_label(self):
        for fen in self.FENS:
            board = board_from_fen(fen)
            self.assertEqual(classify(flip_files(board)), classify(board))

    def test_double_flip_is_identity(self):
        for fen in self.FENS:
            self.assertEqual(board_to_fen(flip_colors(flip_colors(board_from_fen(fen)))), fen)


class SanTest(unittest.TestCase):
    def test_replay_game_ending_in_mate(self):
        board = board_from_fen(START_FEN)
        for san in "e4 e6 d4 b6 a3 Bb7 Nc3 Nh6 Bxh6 gxh6 Be2 Qg5 Bg4 h5 Nf3 Qg6 Nh4 Qg5 Bxh5 Qxh4 "\
                   "Qf3 Kd8 Qxf7 Nc6 Qe8#".split():
            board = play(board, parse_san(board, san))
        self.assertEqual(classify(board), "Checkmate White")

    def test_disambiguation_castling_promotion(self):
        board = board_from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(parse_san(board, "O-O"), (60, 62, None))
        self.assertEqual(parse_san(board, "Rad1"), (56, 59, None))
        board = board_from_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1")
        self.assertEqual(parse_san(board, "a8=N+"), (8, 0, "N"))
        with self.assertRaises(ValueError):
            parse_san(board, "Qb3")


if __name__ == "__main__":
    unittest.main()
