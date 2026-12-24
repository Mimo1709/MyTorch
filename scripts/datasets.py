"""Lecture d'un jeu de données préparé : .npz (rapide) s'il existe, sinon .txt au format du sujet."""

import os

import numpy as np

from analyzer.dataset import ChessData, load_chess_file
from analyzer.encoding import ENCODING_NAME
from analyzer.errors import AnalyzerError


def load_npz(path: str) -> ChessData:
    with np.load(path, allow_pickle=False) as file:
        return ChessData(file["X"], file["y"], [str(side) for side in file["sides"]])


def load_any(path: str, encoding: str = ENCODING_NAME) -> ChessData:
    if not path.endswith(".npz"):
        return load_chess_file(path, require_labels=True, encoding=encoding)
    if encoding != ENCODING_NAME:
        raise AnalyzerError(f"'{path}': .npz files only hold {ENCODING_NAME}, "
                            f"use the .txt file for {encoding}")
    return load_npz(path)


def load_split(directory: str, name: str, encoding: str = ENCODING_NAME) -> ChessData:
    """Le .npz ne contient que l'encodage de référence : les variantes repartent du texte."""
    extensions = (".npz", ".txt") if encoding == ENCODING_NAME else (".txt",)
    for extension in extensions:
        path = os.path.join(directory, name + extension)
        if os.path.exists(path):
            if extension == ".npz":
                return load_npz(path)
            return load_chess_file(path, require_labels=True, encoding=encoding)
    raise AnalyzerError(f"'{directory}': no {name} file for encoding {encoding}")
