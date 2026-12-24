"""Cases attaquées par chaque camp : partagé par l'encodage attacks-909 et par scripts/chess_rules.py.

Cases : 0 = a8, 7 = h8, 56 = a1, 63 = h1 (même ordre que la FEN). squares[s] : lettre FEN ou None.
Une case occupée par une pièce de son propre camp compte comme attaquée (elle est défendue),
et une pièce qui glisse (fou, tour, dame) s'arrête à la première pièce rencontrée.
"""

from typing import List, Optional, Set, Tuple

DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
LINES = ((-1, 0), (1, 0), (0, -1), (0, 1))
KNIGHT_JUMPS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))


def _ray(square: int, direction: Tuple[int, int]) -> Tuple[int, ...]:
    rank, file = divmod(square, 8)
    squares = []
    while True:
        rank, file = rank + direction[0], file + direction[1]
        if not (0 <= rank < 8 and 0 <= file < 8):
            return tuple(squares)
        squares.append(rank * 8 + file)


def _jumps(square: int, offsets) -> Tuple[int, ...]:
    rank, file = divmod(square, 8)
    return tuple((rank + dr) * 8 + file + df for dr, df in offsets
                 if 0 <= rank + dr < 8 and 0 <= file + df < 8)


DIAGONAL_RAYS = [[r for r in (_ray(s, d) for d in DIAGONALS) if r] for s in range(64)]
LINE_RAYS = [[r for r in (_ray(s, d) for d in LINES) if r] for s in range(64)]
KNIGHT_MOVES = [_jumps(s, KNIGHT_JUMPS) for s in range(64)]
KING_MOVES = [_jumps(s, DIAGONALS + LINES) for s in range(64)]
# Cases d'où un pion blanc (qui monte) ou noir (qui descend) attaque la case donnée.
WHITE_PAWN_ATTACKERS = [_jumps(s, ((1, -1), (1, 1))) for s in range(64)]
BLACK_PAWN_ATTACKERS = [_jumps(s, ((-1, -1), (-1, 1))) for s in range(64)]
# Cases attaquées par un pion blanc ou noir posé sur la case donnée.
WHITE_PAWN_TARGETS = BLACK_PAWN_ATTACKERS
BLACK_PAWN_TARGETS = WHITE_PAWN_ATTACKERS


def is_attacked(squares: List[Optional[str]], square: int, by_white: bool) -> bool:
    """La case est-elle attaquée par les blancs (by_white) ou par les noirs ?"""
    knight, king, pawn, bishop, rook, queen = "NKPBRQ" if by_white else "nkpbrq"
    for s in KNIGHT_MOVES[square]:
        if squares[s] == knight:
            return True
    for s in KING_MOVES[square]:
        if squares[s] == king:
            return True
    for s in (WHITE_PAWN_ATTACKERS if by_white else BLACK_PAWN_ATTACKERS)[square]:
        if squares[s] == pawn:
            return True
    for rays, slider in ((DIAGONAL_RAYS, bishop), (LINE_RAYS, rook)):
        for ray in rays[square]:
            for s in ray:
                piece = squares[s]
                if piece is not None:
                    if piece == slider or piece == queen:
                        return True
                    break
    return False


def attacked_squares(squares: List[Optional[str]], by_white: bool) -> Set[int]:
    """Toutes les cases attaquées par un camp, en partant de ses pièces (plus rapide que 64 appels
    à is_attacked, et donne le même résultat)."""
    attacked: Set[int] = set()
    for square, piece in enumerate(squares):
        if piece is None or piece.isupper() != by_white:
            continue
        kind = piece.upper()
        if kind == "P":
            attacked.update((WHITE_PAWN_TARGETS if by_white else BLACK_PAWN_TARGETS)[square])
        elif kind == "N":
            attacked.update(KNIGHT_MOVES[square])
        elif kind == "K":
            attacked.update(KING_MOVES[square])
        else:
            rays = []
            if kind in "BQ":
                rays += DIAGONAL_RAYS[square]
            if kind in "RQ":
                rays += LINE_RAYS[square]
            for ray in rays:
                for s in ray:
                    attacked.add(s)
                    if squares[s] is not None:
                        break
    return attacked
