"""Lecture et validation d'une position en notation FEN."""

import re
from dataclasses import dataclass
from typing import List, Optional

from analyzer.errors import AnalyzerError

PIECES = "PNBRQKpnbrqk"
CASTLING_PATTERN = re.compile(r"^(-|K?Q?k?q?)$")
EN_PASSANT_PATTERN = re.compile(r"^(-|[a-h][36])$")


@dataclass
class Position:
    """board[r][f] : pièce (lettre FEN) ou None. r = 0 est la rangée 8 (en haut), f = 0 la colonne a."""

    board: List[List[Optional[str]]]
    side: str
    castling: str
    en_passant: Optional[str]


def parse_placement(placement: str) -> List[List[Optional[str]]]:
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise AnalyzerError(f"invalid FEN placement '{placement}': expected 8 ranks")
    board = []
    for rank in ranks:
        row: List[Optional[str]] = []
        for char in rank:
            if char in PIECES:
                row.append(char)
            elif char in "12345678":
                row.extend([None] * int(char))
            else:
                raise AnalyzerError(f"invalid FEN placement '{placement}': unexpected '{char}'")
        if len(row) != 8:
            raise AnalyzerError(f"invalid FEN placement '{placement}': rank '{rank}' "
                                f"does not have 8 squares")
        board.append(row)
    return board


def parse_fen(fields: List[str]) -> Position:
    """fields : les champs de la FEN. Les compteurs de coups (5e et 6e champs) sont facultatifs
    et ignorés : ils ne changent jamais l'état échec / mat."""
    if not 4 <= len(fields) <= 6:
        raise AnalyzerError(f"invalid FEN '{' '.join(fields)}': expected 4 to 6 fields")
    placement, side, castling, en_passant = fields[:4]
    board = parse_placement(placement)
    if side not in ("w", "b"):
        raise AnalyzerError(f"invalid FEN side to move '{side}': expected 'w' or 'b'")
    if not castling or not CASTLING_PATTERN.match(castling):
        raise AnalyzerError(f"invalid FEN castling rights '{castling}'")
    if not EN_PASSANT_PATTERN.match(en_passant):
        raise AnalyzerError(f"invalid FEN en passant square '{en_passant}'")
    for counter in fields[4:]:
        if not counter.isdigit():
            raise AnalyzerError(f"invalid FEN move counter '{counter}'")
    return Position(board, side, castling, None if en_passant == "-" else en_passant)
