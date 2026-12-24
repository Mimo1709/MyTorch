"""Crée des réseaux vierges à partir de fichiers de configuration JSON."""

import json
import os
import sys
from typing import Any, Dict, List, Optional

from my_torch.errors import MyTorchError
from my_torch.network import Network

EXIT_SUCCESS = 0
EXIT_ERROR = 84

USAGE = """USAGE
    ./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]

DESCRIPTION
    config_file_i  JSON configuration file describing the neural network to generate.
    nb_i           Number of neural networks to generate from this configuration file."""


def read_config(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError) as error:
        raise MyTorchError(f"'{path}': cannot read configuration ({error})") from None


def generate(config_path: str, count: int) -> List[str]:
    """Écrit <nom>_1.nn ... <nom>_N.nn. Chaque réseau a sa graine, donc ses propres poids."""
    config = read_config(config_path)
    base = os.path.splitext(os.path.basename(config_path))[0]
    seed = config.get("seed") if isinstance(config, dict) else None
    paths = []
    for i in range(1, count + 1):
        path = f"{base}_{i}.nn"
        Network.from_config(config, None if seed is None else seed + i - 1).save(path)
        paths.append(path)
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["--help"], ["-h"]):
        print(USAGE)
        return EXIT_SUCCESS
    try:
        if not argv or len(argv) % 2:
            raise MyTorchError("expected pairs of config_file and nb")
        pairs = list(zip(argv[::2], argv[1::2]))
        for _, count in pairs:
            if not count.isdigit() or int(count) < 1:
                raise MyTorchError(f"invalid number of networks '{count}'")
        for path, count in pairs:
            generate(path, int(count))
    except MyTorchError as error:
        print(f"my_torch_generator: {error}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_SUCCESS
