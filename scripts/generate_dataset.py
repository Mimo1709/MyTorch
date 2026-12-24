"""Construit les fichiers d'entraînement, étiquetés par scripts/chess_rules.py.

Sources : vraies parties (PGN Lichess, domaine public), parties jouées au hasard et positions
tirées au hasard, pour ne pas apprendre uniquement les motifs des parties humaines.

Sorties dans --out :
  train.txt, val.txt, test.txt  autant de positions dans chaque classe
  test_natural.txt              positions de vraies parties, avec leurs vraies proportions
  dataset_stats.json            comptes par fichier et par classe

Le découpage se fait par partie : deux positions d'une même partie restent dans le même fichier,
et aucune position de test (ni son miroir) n'apparaît à l'entraînement.
"""

import argparse
import json
import multiprocessing
import os
import random
import re
import sys
from collections import Counter
from typing import Dict, Iterable, Iterator, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)

from scripts.chess_rules import (START_FEN, Board, board_from_fen, board_to_fen, classify, flip_colors,
                               flip_files, in_check, is_attacked, is_checkmate, legal_moves,
                               parse_san, play)

COMMENT = re.compile(r"\{[^}]*\}")
MOVE_NUMBER = re.compile(r"\d+\.+")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}
SPLITS = ("train", "val", "test")
SWAP = {"White": "Black", "Black": "White"}
# Part des positions gardées pendant la lecture : les mats sont tous gardés.
KEEP_CHECK = 0.25
KEEP_NOTHING = 0.03
KEEP_NATURAL = 0.2
# Part des positions où l'on cherche un coup qui mate, même s'il n'a pas été joué.
SEARCH_MATE = 0.15
RANDOM_GAME_MAX_PLIES = 300
RANDOM_BOARD_PIECES = "PPPPNBRQpppnbrq"

Sample = Tuple[str, str]


def read_games(path: str) -> Iterator[List[str]]:
    """Coups de chaque partie d'un fichier PGN (les lignes de coups commencent par '1.')."""
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.startswith("1."):
                text = MOVE_NUMBER.sub(" ", COMMENT.sub(" ", line))
                moves = [word for word in text.split() if word not in RESULTS]
                if moves:
                    yield moves


def split_of(game_id: int) -> str:
    return "test" if game_id % 10 == 0 else "val" if game_id % 10 == 1 else "train"


def sample_position(board: Board, rng: random.Random, samples: List[Sample]) -> None:
    """Étiquette la position et la garde selon sa classe."""
    if in_check(board):
        if is_checkmate(board) or rng.random() < KEEP_CHECK:
            samples.append((board_to_fen(board), classify(board)))
    elif rng.random() < KEEP_NOTHING:
        samples.append((board_to_fen(board), classify(board)))


def mating_moves(board: Board) -> List[Board]:
    """Positions de mat atteignables en un coup. Seuls les coups qui donnent échec sont testés."""
    found = []
    for move in legal_moves(board):
        after = play(board, move)
        if in_check(after) and is_checkmate(after):
            found.append(after)
    return found


def process_real_game(job: Tuple[int, List[str], int]) -> Tuple[int, List[Sample], List[Sample]]:
    game_id, moves, seed = job
    rng = random.Random(f"{seed}/real/{game_id}")
    board = board_from_fen(START_FEN)
    samples: List[Sample] = []
    natural: List[Sample] = []
    try:
        for san in moves:
            board = play(board, parse_san(board, san))
            sample_position(board, rng, samples)
            if rng.random() < KEEP_NATURAL:
                natural.append((board_to_fen(board), classify(board)))
            if rng.random() < SEARCH_MATE:
                for mate in mating_moves(board):
                    samples.append((board_to_fen(mate), classify(mate)))
    except ValueError as error:
        # Une partie illisible ne doit pas être étiquetée à moitié ; on garde ce qui précède.
        print(f"warning: game {game_id}: {error}", file=sys.stderr)
    return game_id, samples, natural


def process_random_game(job: Tuple[int, int]) -> Tuple[int, List[Sample]]:
    """Partie au hasard, qui saisit le mat quand il est là : beaucoup de finales inhabituelles."""
    game_id, seed = job
    rng = random.Random(f"{seed}/random/{game_id}")
    board = board_from_fen(START_FEN)
    samples: List[Sample] = []
    for _ in range(RANDOM_GAME_MAX_PLIES):
        moves = legal_moves(board)
        if not moves:
            break
        mates = mating_moves(board)
        if mates and rng.random() < 0.5:
            board = rng.choice(mates)
        else:
            board = play(board, rng.choice(moves))
        sample_position(board, rng, samples)
    return game_id, samples


def random_board(rng: random.Random) -> Board:
    """Deux rois et quelques pièces au hasard ; le camp qui ne joue pas n'est pas en échec."""
    while True:
        squares: List = [None] * 64
        cells = rng.sample(range(64), 2 + 8)
        white_king, black_king = cells[0], cells[1]
        if abs(white_king // 8 - black_king // 8) <= 1 and abs(white_king % 8 - black_king % 8) <= 1:
            continue
        squares[white_king] = "K"
        squares[black_king] = "k"
        for cell in cells[2:2 + rng.randint(0, 8)]:
            piece = rng.choice(RANDOM_BOARD_PIECES)
            if piece in "Pp" and cell // 8 in (0, 7):
                continue
            squares[cell] = piece
        white_to_move = rng.random() < 0.5
        king = black_king if white_to_move else white_king
        if not is_attacked(squares, king, white_to_move):
            return Board(squares, white_to_move)


def process_random_board(job: Tuple[int, int]) -> Tuple[int, List[Sample]]:
    game_id, seed = job
    rng = random.Random(f"{seed}/board/{game_id}")
    board = random_board(rng)
    return game_id, [(board_to_fen(board), classify(board))]


def key_of(fen: str) -> str:
    """Identité d'une position : les compteurs de coups ne comptent pas."""
    return " ".join(fen.split()[:4])


def variants(fen: str, label: str) -> Iterable[Sample]:
    """La position et ses 3 images par symétrie : mêmes règles, donc réponse connue."""
    board = board_from_fen(fen)
    words = label.split()
    swapped = " ".join([words[0], SWAP[words[1]]]) if len(words) == 2 else label
    yield fen, label
    yield board_to_fen(flip_colors(board)), swapped
    mirrored = flip_files(board)
    yield board_to_fen(mirrored), label
    yield board_to_fen(flip_colors(mirrored)), swapped


def class_of(label: str) -> str:
    return "Nothing" if label == "Stalemate" else label.split()[0]


def balance(samples: Dict[str, Sample], limit: int, rng: random.Random) -> List[Sample]:
    """Autant de positions par classe : la plus rare, sans dépasser limit, et tout mélangé."""
    by_class: Dict[str, List[Sample]] = {"Nothing": [], "Check": [], "Checkmate": []}
    for sample in samples.values():
        by_class[class_of(sample[1])].append(sample)
    size = min(limit, *(len(group) for group in by_class.values()))
    kept = [s for group in by_class.values() for s in rng.sample(group, size)]
    rng.shuffle(kept)
    return kept


def thin(samples: List[Sample], limit: int, rng: random.Random) -> List[Sample]:
    """Avant les symétries : pas plus de positions par classe que limit n'en demandera, pour que
    la mémoire reste raisonnable avec beaucoup de parties."""
    by_class: Dict[str, List[Sample]] = {}
    for sample in samples:
        by_class.setdefault(class_of(sample[1]), []).append(sample)
    return [s for group in by_class.values() for s in rng.sample(group, min(limit, len(group)))]


def write_samples(path: str, samples: List[Sample]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        for fen, label in samples:
            file.write(f"{fen} {label}\n")


def collect(args: argparse.Namespace) -> Tuple[Dict[str, List[Sample]], List[Sample]]:
    pools: Dict[str, List[Sample]] = {split: [] for split in SPLITS}
    natural: List[Sample] = []
    with multiprocessing.Pool(args.jobs) as pool:
        if args.pgn:
            games = read_games(args.pgn)
            if args.max_games:
                games = (g for i, g in enumerate(games) if i < args.max_games)
            jobs = ((i, moves, args.seed) for i, moves in enumerate(games))
            for count, (game_id, samples, game_natural) in enumerate(
                    pool.imap_unordered(process_real_game, jobs, chunksize=64), start=1):
                pools[split_of(game_id)].extend(samples)
                if split_of(game_id) == "test":
                    natural.extend(game_natural)
                if count % 10000 == 0:
                    print(f"{count} real games read", flush=True)
        jobs = ((i, args.seed) for i in range(args.random_games))
        for game_id, samples in pool.imap_unordered(process_random_game, jobs, chunksize=8):
            pools[split_of(game_id)].extend(samples)
        print("random games done", flush=True)
        jobs = ((i, args.seed) for i in range(args.random_boards))
        for game_id, samples in pool.imap_unordered(process_random_board, jobs, chunksize=256):
            pools[split_of(game_id)].extend(samples)
        print("random boards done", flush=True)
    return pools, natural


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pgn", help="PGN file of real games (not compressed)")
    parser.add_argument("--max-games", type=int, default=0, help="read at most N games (0: all)")
    parser.add_argument("--random-games", type=int, default=0, help="number of random games")
    parser.add_argument("--random-boards", type=int, default=0, help="number of random boards")
    parser.add_argument("--per-class", type=int, default=150000, help="max train positions per class")
    parser.add_argument("--out", default="data", help="output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    pools, natural = collect(args)

    # Le test d'abord : ses positions et leurs miroirs sont ensuite exclus des autres fichiers.
    test = {key_of(fen): (fen, label) for fen, label in pools["test"]}
    forbidden = {key_of(fen) for fen, label in pools["test"] for fen, _ in variants(fen, label)}
    forbidden |= {key_of(v) for fen, label in natural for v, _ in variants(fen, label)}
    files = {"test": balance(test, args.per_class, rng), "test_natural": natural}
    for split, limit in (("train", args.per_class), ("val", args.per_class // 8)):
        unique: Dict[str, Sample] = {}
        for sample in thin(pools[split], limit, rng):
            for fen, label in variants(*sample):
                key = key_of(fen)
                if key not in forbidden:
                    unique.setdefault(key, (fen, label))
        forbidden |= set(unique)
        files[split] = balance(unique, limit, rng)

    stats = {}
    for name, samples in files.items():
        write_samples(os.path.join(args.out, f"{name}.txt"), samples)
        stats[name] = dict(Counter(class_of(label) for _, label in samples))
        print(name, len(samples), stats[name], flush=True)
    with open(os.path.join(args.out, "dataset_stats.json"), "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
