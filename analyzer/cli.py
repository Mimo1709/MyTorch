"""Lecture des arguments et point d'entrée de my_torch_analyzer."""

import os
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional

from analyzer.dataset import load_chess_file
from analyzer.encoding import ENCODING_NAME, ENCODINGS
from analyzer.errors import AnalyzerError
from analyzer.labels import CLASSES, format_prediction
from my_torch.errors import MyTorchError
from my_torch.network import Network

EXIT_SUCCESS = 0
EXIT_ERROR = 84
# En dessous, garder une validation n'aurait pas de sens : tout sert à l'entraînement.
MIN_BOARDS_FOR_VALIDATION = 20
INTERNAL_VALIDATION = 0.1

USAGE = """USAGE
    ./my_torch_analyzer [--predict | --train [--save SAVEFILE] [--history CSVFILE]] LOADFILE CHESSFILE

DESCRIPTION
    --train    Launch the neural network in training mode. Each chessboard in FILE must
               contain inputs to send to the neural network in FEN notation and the expected
               output separated by space. If specified, the newly trained neural network
               will be saved in SAVEFILE. Otherwise, it will be saved in the original LOADFILE.
    --predict  Launch the neural network in prediction mode. Each chessboard in FILE must
               contain inputs to send to the neural network in FEN notation, and optionally
               an expected output.
    --save     Save neural network into SAVEFILE. Only works in train mode.
    --history  Write the scores of each epoch into CSVFILE. Only works in train mode.
    LOADFILE   File containing an artificial neural network
    CHESSFILE  File containing chessboards"""


@dataclass
class Arguments:
    mode: str
    load_file: str
    chess_file: str
    save_file: Optional[str] = None
    history_file: Optional[str] = None


def parse_arguments(argv: List[str]) -> Arguments:
    mode = None
    save_file = None
    history_file = None
    positional = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--predict", "--train"):
            if mode is not None:
                raise AnalyzerError("only one of --predict or --train can be given")
            mode = arg[2:]
        elif arg == "--save":
            if save_file is not None:
                raise AnalyzerError("--save can only be given once")
            i += 1
            if i >= len(argv):
                raise AnalyzerError("--save requires a SAVEFILE")
            save_file = argv[i]
        elif arg == "--history":
            if history_file is not None:
                raise AnalyzerError("--history can only be given once")
            i += 1
            if i >= len(argv):
                raise AnalyzerError("--history requires a CSVFILE")
            history_file = argv[i]
        elif arg.startswith("-"):
            raise AnalyzerError(f"unknown option '{arg}'")
        else:
            positional.append(arg)
        i += 1
    if mode is None:
        raise AnalyzerError("one of --predict or --train is required")
    if save_file is not None and mode != "train":
        raise AnalyzerError("--save only works in train mode")
    if history_file is not None and mode != "train":
        raise AnalyzerError("--history only works in train mode")
    if len(positional) != 2:
        raise AnalyzerError("expected exactly LOADFILE and CHESSFILE")
    return Arguments(mode, positional[0], positional[1], save_file, history_file)


def check_readable(path: str) -> None:
    if not os.path.isfile(path):
        raise AnalyzerError(f"'{path}': no such file")
    if not os.access(path, os.R_OK):
        raise AnalyzerError(f"'{path}': permission denied")


def check_writable(path: str) -> None:
    """Vérifié avant l'entraînement : mieux vaut échouer tout de suite qu'après des heures."""
    directory = os.path.dirname(path) or "."
    if not os.path.isdir(directory) or not os.access(directory, os.W_OK):
        raise AnalyzerError(f"'{path}': cannot write in this directory")
    if os.path.isdir(path) or (os.path.exists(path) and not os.access(path, os.W_OK)):
        raise AnalyzerError(f"'{path}': cannot write this file")


def encoding_of(network: Network) -> str:
    return network.metadata.get("encoding", ENCODING_NAME)


def load_network(path: str) -> Network:
    network = Network.load(path)
    encoding = encoding_of(network)
    if encoding not in ENCODINGS:
        raise AnalyzerError(f"'{path}': unknown encoding '{encoding}'")
    if network.input_size != ENCODINGS[encoding] or network.output_size != len(CLASSES):
        raise AnalyzerError(f"'{path}': expected {ENCODINGS[encoding]} inputs and {len(CLASSES)} "
                            f"outputs, got {network.input_size} and {network.output_size}")
    return network


def predict(args: Arguments) -> None:
    network = load_network(args.load_file)
    data = load_chess_file(args.chess_file, encoding=encoding_of(network))
    classes = network.predict(data.X)
    lines = [format_prediction(int(c), side) for c, side in zip(classes, data.sides)]
    print("\n".join(lines))


def write_history(path: str, history: Dict[str, List[float]]) -> None:
    try:
        with open(path, "w", encoding="utf-8") as file:
            file.write(",".join(["epoch"] + list(history)) + "\n")
            for epoch, values in enumerate(zip(*history.values()), start=1):
                file.write(",".join([str(epoch)] + [f"{v:.6g}" for v in values]) + "\n")
    except OSError as error:
        raise AnalyzerError(f"'{path}': cannot write history ({error})") from None


def print_epoch(epoch: int, scores: Dict[str, float]) -> None:
    text = "  ".join(f"{key}={value:.4f}" for key, value in scores.items()
                     if key != "learning_rate")
    print(f"epoch {epoch}  {text}", file=sys.stderr, flush=True)


def train(args: Arguments) -> None:
    save_file = args.save_file or args.load_file
    check_writable(save_file)
    if args.history_file is not None:
        check_writable(args.history_file)
    network = load_network(args.load_file)
    data = load_chess_file(args.chess_file, require_labels=True, encoding=encoding_of(network))
    settings = network.training_config
    if len(data.y) >= MIN_BOARDS_FOR_VALIDATION:
        # 10 % du fichier restent hors entraînement, pour suivre le surapprentissage et s'arrêter.
        if settings["validation_split"] == 0.0:
            settings["validation_split"] = INTERNAL_VALIDATION
    elif settings["patience"] is not None or settings["validation_split"] > 0.0:
        settings.update(patience=None, validation_split=0.0)
        print("too few chessboards for validation: training on all of them", file=sys.stderr)
    network.metadata.update(encoding=encoding_of(network), classes=CLASSES)
    history = network.train(data.X, data.y, on_epoch=print_epoch)
    network.save(save_file)
    if args.history_file is not None:
        write_history(args.history_file, history)


def run(args: Arguments) -> None:
    check_readable(args.load_file)
    check_readable(args.chess_file)
    if args.mode == "predict":
        predict(args)
    else:
        train(args)


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["--help"], ["-h"]):
        print(USAGE)
        return EXIT_SUCCESS
    try:
        run(parse_arguments(argv))
    except BrokenPipeError:
        # Lecteur parti (ex. `| head -n 5`) : ce n'est pas une erreur du programme.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_SUCCESS
    except (AnalyzerError, MyTorchError) as error:
        print(f"my_torch_analyzer: {error}", file=sys.stderr)
        return EXIT_ERROR
    except Exception:
        traceback.print_exc()
        return EXIT_ERROR
    return EXIT_SUCCESS
