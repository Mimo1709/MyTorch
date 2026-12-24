"""Règles complètes des échecs : l'algorithme classique qui étiquette les données d'entraînement.

Ne sert jamais à prédire : c'est le réseau qui répond dans my_torch_analyzer.
Cases : 0 = a8, 7 = h8, 56 = a1, 63 = h1 (même ordre que la FEN).
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from analyzer.attacks import DIAGONAL_RAYS, KING_MOVES, KNIGHT_MOVES, LINE_RAYS, is_attacked
from analyzer.fen import parse_fen

Move = Tuple[int, int, Optional[str]]

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
PROMOTIONS = "QRBN"
# Droits de roque perdus quand une pièce quitte (ou prend sur) cette case.
CASTLING_LOST = {60: "KQ", 63: "K", 56: "Q", 4: "kq", 7: "k", 0: "q"}
# Roque : droit → (case du roi, cases à vider, case d'arrivée du roi, case traversée, tour).
CASTLES = {
    "K": (60, (61, 62), 62, 61, 63, "R"),
    "Q": (60, (57, 58, 59), 58, 59, 56, "R"),
    "k": (4, (5, 6), 6, 5, 7, "r"),
    "q": (4, (1, 2, 3), 2, 3, 0, "r"),
}


@dataclass
class Board:
    squares: List[Optional[str]]
    white_to_move: bool
    castling: str = ""
    en_passant: Optional[int] = None
    halfmove: int = 0
    fullmove: int = 1


def square_index(name: str) -> int:
    return (8 - int(name[1])) * 8 + "abcdefgh".index(name[0])


def square_name(square: int) -> str:
    rank, file = divmod(square, 8)
    return f"{'abcdefgh'[file]}{8 - rank}"


def board_from_fen(fen: str) -> Board:
    fields = fen.split()
    position = parse_fen(fields)
    squares = [piece for row in position.board for piece in row]
    castling = "" if position.castling == "-" else position.castling
    en_passant = None if position.en_passant is None else square_index(position.en_passant)
    halfmove = int(fields[4]) if len(fields) > 4 else 0
    fullmove = int(fields[5]) if len(fields) > 5 else 1
    return Board(squares, position.side == "w", castling, en_passant, halfmove, fullmove)


def board_to_fen(board: Board) -> str:
    ranks = []
    for start in range(0, 64, 8):
        text = ""
        empty = 0
        for piece in board.squares[start:start + 8]:
            if piece is None:
                empty += 1
            else:
                text += (str(empty) if empty else "") + piece
                empty = 0
        ranks.append(text + (str(empty) if empty else ""))
    en_passant = "-" if board.en_passant is None else square_name(board.en_passant)
    return (f"{'/'.join(ranks)} {'w' if board.white_to_move else 'b'} {board.castling or '-'} "
            f"{en_passant} {board.halfmove} {board.fullmove}")


def in_check(board: Board) -> bool:
    """Le camp au trait est-il en échec ?"""
    king = board.squares.index("K" if board.white_to_move else "k")
    return is_attacked(board.squares, king, not board.white_to_move)


def _pawn_moves(board: Board, square: int, moves: List[Move]) -> None:
    squares = board.squares
    white = board.white_to_move
    step = -8 if white else 8
    start_rank, last_rank = (6, 0) if white else (1, 7)
    rank, file = divmod(square, 8)

    def add(target: int) -> None:
        if target // 8 == last_rank:
            moves.extend((square, target, p if white else p.lower()) for p in PROMOTIONS)
        else:
            moves.append((square, target, None))

    forward = square + step
    if squares[forward] is None:
        add(forward)
        if rank == start_rank and squares[forward + step] is None:
            moves.append((square, forward + step, None))
    for df in (-1, 1):
        if 0 <= file + df < 8:
            target = forward + df
            piece = squares[target]
            if target == board.en_passant or (piece is not None and piece.isupper() != white):
                add(target)


def pseudo_moves(board: Board) -> List[Move]:
    """Coups qui respectent le déplacement des pièces, sans vérifier que le roi reste à l'abri."""
    squares = board.squares
    white = board.white_to_move
    moves: List[Move] = []
    for square, piece in enumerate(squares):
        if piece is None or piece.isupper() != white:
            continue
        kind = piece.upper()
        if kind == "P":
            _pawn_moves(board, square, moves)
        elif kind in "NK":
            for target in (KNIGHT_MOVES if kind == "N" else KING_MOVES)[square]:
                other = squares[target]
                if other is None or other.isupper() != white:
                    moves.append((square, target, None))
        else:
            rays = []
            if kind != "R":
                rays += DIAGONAL_RAYS[square]
            if kind != "B":
                rays += LINE_RAYS[square]
            for ray in rays:
                for target in ray:
                    other = squares[target]
                    if other is None:
                        moves.append((square, target, None))
                    else:
                        if other.isupper() != white:
                            moves.append((square, target, None))
                        break
    for right in ("KQ" if white else "kq"):
        if right not in board.castling:
            continue
        king, empty, target, crossed, rook_square, rook = CASTLES[right]
        if squares[king] == ("K" if white else "k") and squares[rook_square] == rook \
                and all(squares[s] is None for s in empty) \
                and not is_attacked(squares, king, not white) \
                and not is_attacked(squares, crossed, not white):
            moves.append((king, target, None))
    return moves


def play(board: Board, move: Move) -> Board:
    """Renvoie la position après le coup, sans modifier board."""
    start, target, promotion = move
    squares = board.squares.copy()
    piece = squares[start]
    captured = squares[target]
    kind = piece.upper()
    en_passant = None
    if kind == "P":
        if target == board.en_passant:
            squares[start // 8 * 8 + target % 8] = None
        elif abs(target - start) == 16:
            en_passant = (start + target) // 2
    elif kind == "K" and abs(target - start) == 2:
        rook_from, rook_to = (start + 3, start + 1) if target > start else (start - 4, start - 1)
        squares[rook_to] = squares[rook_from]
        squares[rook_from] = None
    squares[target] = promotion or piece
    squares[start] = None
    castling = board.castling
    if castling:
        for square in (start, target):
            for right in CASTLING_LOST.get(square, ""):
                castling = castling.replace(right, "")
    halfmove = 0 if kind == "P" or captured is not None else board.halfmove + 1
    fullmove = board.fullmove + (0 if board.white_to_move else 1)
    return Board(squares, not board.white_to_move, castling, en_passant, halfmove, fullmove)


def _is_legal(next_board: Board) -> bool:
    """Après un coup, le roi de celui qui vient de jouer ne doit pas être attaquable."""
    king = next_board.squares.index("k" if next_board.white_to_move else "K")
    return not is_attacked(next_board.squares, king, next_board.white_to_move)


def legal_moves(board: Board) -> List[Move]:
    return [move for move in pseudo_moves(board) if _is_legal(play(board, move))]


def has_legal_move(board: Board) -> bool:
    return any(_is_legal(play(board, move)) for move in pseudo_moves(board))


def is_checkmate(board: Board) -> bool:
    return in_check(board) and not has_legal_move(board)


def classify(board: Board) -> str:
    """La réponse attendue, au format du sujet : la couleur est celle qui donne l'échec."""
    checked = in_check(board)
    moves = has_legal_move(board)
    if checked:
        attacker = "Black" if board.white_to_move else "White"
        return f"{'Check' if moves else 'Checkmate'} {attacker}"
    return "Nothing" if moves else "Stalemate"


def perft(board: Board, depth: int) -> int:
    """Nombre de suites de coups légaux : se compare à des valeurs de référence connues."""
    moves = legal_moves(board)
    if depth == 1:
        return len(moves)
    return sum(perft(play(board, move), depth - 1) for move in moves)


def parse_san(board: Board, san: str) -> Move:
    """Traduit un coup de PGN ('Nbd7', 'exd8=Q+', 'O-O'). ValueError s'il est illégal ou ambigu."""
    text = san.rstrip("+#!?")
    moves = legal_moves(board)
    white = board.white_to_move
    if text in ("O-O", "O-O-O"):
        king = 60 if white else 4
        target = king + (2 if text == "O-O" else -2)
        found = [m for m in moves if m[0] == king and m[1] == target
                 and board.squares[king].upper() == "K"]
    else:
        promotion = None
        if "=" in text:
            text, promotion = text.split("=")
            promotion = promotion if white else promotion.lower()
        kind = text[0] if text[0] in "NBRQK" else "P"
        target = square_index(text[-2:])
        hint = text[:-2].replace("x", "")
        if kind != "P":
            hint = hint[1:]
        piece = kind if white else kind.lower()
        found = [m for m in moves if m[1] == target and m[2] == promotion
                 and board.squares[m[0]] == piece
                 and all(c in square_name(m[0]) for c in hint)]
    if len(found) != 1:
        raise ValueError(f"cannot resolve move '{san}' in {board_to_fen(board)}")
    return found[0]


def flip_colors(board: Board) -> Board:
    """Échange les camps et retourne l'échiquier : les blancs jouent ce que jouaient les noirs."""
    squares = [None] * 64
    for square, piece in enumerate(board.squares):
        rank, file = divmod(square, 8)
        squares[(7 - rank) * 8 + file] = None if piece is None else piece.swapcase()
    en_passant = None
    if board.en_passant is not None:
        rank, file = divmod(board.en_passant, 8)
        en_passant = (7 - rank) * 8 + file
    castling = "".join(c for c in "KQkq" if c.swapcase() in board.castling)
    return Board(squares, not board.white_to_move, castling, en_passant,
                 board.halfmove, board.fullmove)


def flip_files(board: Board) -> Board:
    """Miroir gauche-droite. Les droits de roque disparaissent (ils n'ont plus de sens), ce qui ne
    change jamais l'état échec / mat : on ne peut pas roquer pour sortir d'un échec."""
    squares = [None] * 64
    for square, piece in enumerate(board.squares):
        rank, file = divmod(square, 8)
        squares[rank * 8 + 7 - file] = piece
    en_passant = None
    if board.en_passant is not None:
        rank, file = divmod(board.en_passant, 8)
        en_passant = rank * 8 + 7 - file
    return Board(squares, board.white_to_move, "", en_passant, board.halfmove, board.fullmove)
