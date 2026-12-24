"""Chargement d'un fichier d'échiquiers : une FEN par ligne, suivie ou non de la réponse attendue."""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from analyzer.encoding import ENCODING_NAME, encode
from analyzer.errors import AnalyzerError
from analyzer.fen import parse_fen
from analyzer.labels import label_to_class, split_label


@dataclass
class ChessData:
    """X : entrées (n, 781) en uint8. sides : 'w' / 'b' de chaque échiquier, pour la couleur.
    y : classe attendue de chaque échiquier, ou -1 quand la ligne n'en donne pas."""

    X: np.ndarray
    y: np.ndarray
    sides: List[str]

    @property
    def has_all_labels(self) -> bool:
        return bool(len(self.y)) and bool(np.all(self.y >= 0))


# Encodage par paquets : une position décodée pèse bien plus lourd que ses 781 octets.
ENCODE_CHUNK = 50000


def parse_lines(lines: List[str], source: str = "chessfile",
                encoding: str = ENCODING_NAME) -> ChessData:
    positions = []
    labels = []
    sides: List[str] = []
    chunks = []
    for number, line in enumerate(lines, start=1):
        tokens = line.split()
        if not tokens:
            continue
        fields, label = split_label(tokens)
        try:
            positions.append(parse_fen(fields))
            labels.append(-1 if label is None else label_to_class(label))
        except AnalyzerError as error:
            raise AnalyzerError(f"{source}, line {number}: {error}") from None
        if len(positions) == ENCODE_CHUNK:
            chunks.append(encode(positions, encoding))
            sides.extend(p.side for p in positions)
            positions = []
    if positions:
        chunks.append(encode(positions, encoding))
        sides.extend(p.side for p in positions)
    if not chunks:
        raise AnalyzerError(f"{source}: no chessboard found")
    return ChessData(np.concatenate(chunks), np.asarray(labels, dtype=np.int64), sides)


def load_chess_file(path: str, require_labels: bool = False,
                    encoding: str = ENCODING_NAME) -> ChessData:
    try:
        with open(path, encoding="utf-8") as file:
            lines = file.readlines()
    except (OSError, UnicodeDecodeError) as error:
        raise AnalyzerError(f"'{path}': cannot read file ({error})") from None
    data = parse_lines(lines, path, encoding)
    if require_labels and not data.has_all_labels:
        missing = int(np.argmax(data.y < 0)) + 1
        raise AnalyzerError(f"{path}: chessboard {missing} has no expected output")
    return data
