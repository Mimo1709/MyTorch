"""Réponses : le réseau prédit 3 classes, la couleur est déduite de qui doit jouer."""

from typing import List, Optional, Tuple

from analyzer.errors import AnalyzerError

CLASSES = ["Nothing", "Check", "Checkmate"]
COLORS = ("White", "Black")
# Le pat n'est pas appris (bonus du sujet) : il compte comme "Nothing", sans faire échouer le fichier.
STALEMATE = "Stalemate"


def split_label(tokens: List[str]) -> Tuple[List[str], Optional[str]]:
    """Sépare les mots d'une ligne en (champs FEN, réponse ou None).
    Accepte les trois niveaux du sujet : 'Check', 'Checkmate', 'Checkmate White'..."""
    if len(tokens) >= 2 and tokens[-1] in COLORS and tokens[-2] in CLASSES[1:]:
        return tokens[:-2], " ".join(tokens[-2:])
    if tokens and (tokens[-1] in CLASSES or tokens[-1] == STALEMATE):
        return tokens[:-1], tokens[-1]
    return tokens, None


def label_to_class(label: str) -> int:
    """'Check White' → 1. La couleur est ignorée : le réseau ne l'apprend pas."""
    if label == STALEMATE:
        return CLASSES.index("Nothing")
    words = label.split()
    if not words or words[0] not in CLASSES or len(words) > 2 or (
            len(words) == 2 and (words[0] == "Nothing" or words[1] not in COLORS)):
        raise AnalyzerError(f"invalid expected output '{label}'")
    return CLASSES.index(words[0])


def attacker_color(side: str) -> str:
    """Celui qui donne l'échec est celui qui ne joue pas : noirs au trait → 'White'."""
    return "White" if side == "b" else "Black"


def format_prediction(class_index: int, side: str) -> str:
    """1 + noirs au trait → 'Check White'. 'Nothing' n'a pas de couleur."""
    name = CLASSES[class_index]
    if name == "Nothing":
        return name
    return f"{name} {attacker_color(side)}"
