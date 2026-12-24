"""Préparation du dataset fourni : doublons, contradictions, séparation sans fuite."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from analyzer.errors import AnalyzerError
from scripts.datasets import load_any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = "abcdefgh"


def position(i):
    """Une position différente pour chaque i : un roi blanc et une tour selon les chiffres de i."""
    king, rook = i % 8, (i // 8) % 8
    rows = ["8"] * 8
    rows[3 + (i // 64) % 3] = f"{rook}r{7 - rook}" if rook else f"r7"
    rows[7] = f"{king}K{7 - king}" if king else "K7"
    rows[0] = "k7" if i % 2 else "7k"
    return f"{'/'.join(r.replace('0', '') for r in rows)} w - - 0 1"


class PrepareDataTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.raw = os.path.join(self.directory.name, "raw")
        self.out = os.path.join(self.directory.name, "prepared")
        positions = [position(i) for i in range(192)]
        os.makedirs(os.path.join(self.raw, "nothing"))
        os.makedirs(os.path.join(self.raw, "check"))
        with open(os.path.join(self.raw, "nothing", "10_pieces.txt"), "w", encoding="utf-8") as file:
            for fen in positions[:150]:
                file.write(f"{fen} Nothing\n")
            file.write(f"{positions[0]} Nothing\n")      # doublon
            file.write(f"{positions[1]} Check Black\n")  # contradiction
        with open(os.path.join(self.raw, "check", "20_pieces.txt"), "w", encoding="utf-8") as file:
            for fen in positions[150:]:
                file.write(f"{fen} Check Black\n")

    def run_script(self, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "prepare_data.py"),
                               "--raw", self.raw, "--out", self.out, *args],
                              capture_output=True, text=True, check=False)

    def read_keys(self, name):
        with open(os.path.join(self.out, f"{name}.txt"), encoding="utf-8") as file:
            return {" ".join(line.split()[:4]) for line in file}

    def test_split(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(os.path.join(self.out, "split_info.json"), encoding="utf-8") as file:
            info = json.load(file)
        self.assertEqual(info["duplicates"], 2)
        self.assertEqual(info["contradictions_removed"], 1)
        self.assertEqual(info["kept"], 191)
        train, val, test = (self.read_keys(name) for name in ("train", "val", "test"))
        self.assertEqual(len(train | val | test), 191)
        self.assertFalse(train & test or train & val or val & test)
        shares = [info["sets"][n]["classes"]["Nothing"] / info["sets"][n]["size"]
                  for n in ("train", "val", "test")]
        self.assertLess(max(shares) - min(shares), 0.05)
        with np.load(os.path.join(self.out, "train.npz"), allow_pickle=False) as data:
            self.assertEqual(data["X"].shape[1], 781)
            self.assertEqual(len(data["origin"]), len(train))

    def test_same_seed_same_split(self):
        self.run_script()
        first = self.read_keys("test")
        self.run_script()
        self.assertEqual(first, self.read_keys("test"))

    def test_missing_directory(self):
        self.assertEqual(self.run_script("--raw", os.path.join(self.raw, "nope")).returncode, 84)


class LoadAnyTest(unittest.TestCase):
    def test_npz_is_refused_for_another_encoding(self):
        with self.assertRaises(AnalyzerError):
            load_any("test.npz", "flipped-781")


if __name__ == "__main__":
    unittest.main()
