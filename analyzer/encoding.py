"""Traduction d'une position en nombres (0 ou 1) pour le réseau. Encodage de référence, onehot-781 :

  0 - 767  une case par (type de pièce, case) : index = pièce * 64 + rangée * 8 + colonne,
           pièces dans l'ordre PNBRQKpnbrqk, rangée 0 = rangée 8 de l'échiquier
      768  1 si les blancs jouent
  769 - 772  droits de roque K, Q, k, q
  773 - 780  colonne de la prise en passant (a à h), tout à 0 s'il n'y en a pas

Variantes, comparées dans le journal d'expériences :
  flipped-781      mêmes entrées, position toujours vue par le camp qui joue
  no-castling-769  seulement les pièces et le trait
  attacks-909      flipped-781, puis les cases attaquées (essai 024) :
                     781 - 844  case attaquée par le camp qui joue (index 781 + case)
                     845 - 908  case attaquée par l'autre camp (index 845 + case)
                   Le réseau reçoit ce que chaque pièce menace, pas la réponse : savoir si le roi
                   est en échec ou s'il peut s'échapper reste à sa charge.
"""

from typing import List

import numpy as np

from analyzer.attacks import attacked_squares
from analyzer.errors import AnalyzerError
from analyzer.fen import PIECES, Position

ENCODING_NAME = "onehot-781"
INPUT_SIZE = 781
SIDE_INDEX = 768
CASTLING_INDEX = 769
EN_PASSANT_INDEX = 773
OWN_ATTACKS_INDEX = 781
THEIR_ATTACKS_INDEX = 845
ENCODINGS = {ENCODING_NAME: INPUT_SIZE, "flipped-781": INPUT_SIZE, "no-castling-769": 769,
             "attacks-909": 909}


def flipped(position: Position) -> Position:
    """Même position, vue par le camp qui joue : les noirs au trait deviennent les blancs."""
    if position.side == "w":
        return position
    board = [[None if piece is None else piece.swapcase() for piece in row]
             for row in reversed(position.board)]
    castling = "".join(c for c in "KQkq" if c.swapcase() in position.castling) or "-"
    en_passant = position.en_passant
    if en_passant is not None:
        en_passant = en_passant[0] + ("6" if en_passant[1] == "3" else "3")
    return Position(board, "w", castling, en_passant)


def active_indices(position: Position, encoding: str = ENCODING_NAME) -> List[int]:
    """Positions des 1 dans le vecteur de la position."""
    if encoding in ("flipped-781", "attacks-909"):
        position = flipped(position)
    indices = [PIECES.index(piece) * 64 + r * 8 + f
               for r, row in enumerate(position.board)
               for f, piece in enumerate(row) if piece is not None]
    if position.side == "w":
        indices.append(SIDE_INDEX)
    if encoding == "no-castling-769":
        return indices
    indices.extend(CASTLING_INDEX + "KQkq".index(c) for c in position.castling if c != "-")
    if position.en_passant is not None:
        indices.append(EN_PASSANT_INDEX + "abcdefgh".index(position.en_passant[0]))
    if encoding == "attacks-909":
        # Après flipped(), le camp qui joue a toujours les pièces blanches.
        squares = [piece for row in position.board for piece in row]
        indices.extend(OWN_ATTACKS_INDEX + s for s in attacked_squares(squares, True))
        indices.extend(THEIR_ATTACKS_INDEX + s for s in attacked_squares(squares, False))
    return indices


def encode(positions: List[Position], encoding: str = ENCODING_NAME) -> np.ndarray:
    """(n, entrées) en uint8 : 1 octet par valeur, converti en réels batch par batch à l'entraînement."""
    if encoding not in ENCODINGS:
        raise AnalyzerError(f"unknown encoding '{encoding}'")
    X = np.zeros((len(positions), ENCODINGS[encoding]), dtype=np.uint8)
    rows: List[int] = []
    cols: List[int] = []
    for i, position in enumerate(positions):
        indices = active_indices(position, encoding)
        rows.extend([i] * len(indices))
        cols.extend(indices)
    X[rows, cols] = 1
    return X
