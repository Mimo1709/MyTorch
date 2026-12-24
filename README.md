# ♟️ MyTorch

🇬🇧 English · [🇫🇷 Version française](README.fr.md)

**A neural network library written from scratch, which learns to read a chess game.**

Show it a chessboard and it answers: nothing, check, or checkmate, and by which colour. The result: **95.94% correct answers on 71,554 positions it had never seen.**

`Python` `numpy` `Neural networks` `Backpropagation` `Parallel computing`

![The end of Carlsen – Karjakin in 3D, with the network's answers after each move](docs/images/game_3d_en.gif)

The end of Carlsen – Karjakin, tie-break of the 2016 World Championship. The bars show our network's real answers, correct on all 102 positions. Karjakin resigned after 50. Qh6+; the checkmate shown is one of the two forced lines.

**Contents:** [The project](#the-project) · [Technologies](#technologies) · [How it works](#how-it-works) · [Results](#results) · [What we learned](#what-we-learned) · [Usage](#usage)

## The project

PyTorch and TensorFlow let you create a neural network in a few lines, without seeing what happens inside. Here the goal is the opposite: **rebuild that machinery ourselves**, then prove it works on a real problem.

So the project has two parts:

1. **A generic library**, `my_torch/`, which creates, trains, saves and reloads neural networks. It knows nothing about chess.
2. **A chess analyser**, `analyzer/`, which uses it to tell whether a king is in check or checkmated.

The rule of the game: no neural network library. Only numpy is allowed, to multiply matrices.

Why is it hard? A computer can work out a checkmate from the rules. Our network calculates no moves at all: it has to recognise the situation at a glance, from examples.

The project was built by a team of two during my studies at EPITECH, in October and November 2026. My teammate preferred not to be named.

## Technologies

| Tool | What it is for |
|---|---|
| **Python 3** | The whole project, about 4,000 lines |
| **numpy** | Matrix calculations, and nothing else |
| **matplotlib** | The charts in the experiment log |
| **multiprocessing** | Preparing millions of positions on 16 cores |
| **unittest** | 71 tests: gradients, chess rules, saving, and more |
| **Lichess games** | Positions from real games, in the public domain |

**Written by hand:** the neuron layers, backpropagation, the Adam and SGD optimisers, the activation and loss functions, weight initialisation, dropout, L2 regularisation, early stopping, the save format, and the complete rules of chess to label our own data.

## How it works

```
Chessboard (FEN) ─► 909 numbers ─► 512 neurons ─► 256 neurons ─► 3 answers
                                                                 nothing · check · mate
```

**1. Turn the board into numbers.** A network only understands numbers. Each position becomes a list of 909 values, 0 or 1: where each piece is, whose turn it is, and which squares each side attacks.

**2. Pass those numbers through the network.** Each layer combines the values from the previous one with its weights. The final network has 598,019 of them. The last layer gives a probability to each of the three answers.

**3. Learn from mistakes.** During training, the network's answer is compared with the right one. Backpropagation goes back through the layers to find which weights caused the error, and the Adam optimiser nudges them. This is repeated over 3.5 million positions, several times.

**4. Avoid memorising.** Dropout switches off random neurons, L2 regularisation keeps the weights small, and early stopping ends the training as soon as the network stops improving on new positions.

The colour does not need to be learned: only the player to move can be in check.

## Results

| Situation | Precision | Recall | F1 score |
|---|---|---|---|
| Nothing | 0.998 | 0.997 | 0.998 |
| Check | 0.972 | 0.911 | 0.940 |
| Checkmate | 0.882 | 0.964 | 0.921 |

The test positions were set aside from the start and used only once, at the very end. The program analyses 100,000 positions in about 7 seconds.

The first network only reached 61%. It took 26 documented experiments to get here:

![Network progress, from 61.3% to 96.1% correct answers on validation](docs/images/progression_en.png)

## What we learned

**What the network sees matters more than its size.** Showing it the board from the point of view of the player to move gained 5 points. Showing it the attacked squares gained almost 3 more.

**More data does not fix everything.** At one point, a million extra positions changed nothing. The network needed the right information first. After that, data became useful again.

**A network can pretend to learn.** The first one scored 100% in training and 61% on new positions: it was reciting. We learned to spot that trap and fix it.

**More cores does not mean faster.** With 16 threads, training was 4 times slower than with 4: our matrices are too small to be split that much.

**Measure before deciding.** One setting changed per experiment, every result written down, failures included. It is all in the [experiment log](docs/EXPERIMENTS.md) (in French).

## Usage

### Install

You need Python 3. A trained network is included.

```sh
git clone https://github.com/Mimo1709/MyTorch.git
cd MyTorch
pip install -r requirements.txt
make
```

### Analyse positions

Each line of the file describes a board in FEN notation, the standard chess format. Most chess websites can export it.

```sh
echo "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3" > positions.txt
./my_torch_analyzer --predict my_torch_network_final.nn positions.txt
```

The program prints one answer per line: `Nothing`, `Check White`, `Check Black`, `Checkmate White` or `Checkmate Black`. The colour is the side giving check or checkmate.

### Create and train your own network

```sh
# Creates a blank network from a configuration
./my_torch_generator configs/025_attacks_combined_512.conf 1

# Trains it on a file of positions, each followed by the right answer
./my_torch_analyzer --train --save my_network.nn 025_attacks_combined_512_1.nn labelled_positions.txt
```

### Use the library for something else

`my_torch` works on other problems. Here it learns XOR:

```python
import numpy as np
from my_torch.network import Network

network = Network.from_config({
    "seed": 42,
    "network": {"input_size": 2, "init": "he",
                "layers": [{"size": 8, "activation": "tanh"},
                           {"size": 2, "activation": "softmax"}]},
    "training": {"optimizer": {"name": "adam", "learning_rate": 0.01},
                 "batch_size": 4, "epochs": 500},
})

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])
network.train(X, y)
print(network.predict(X))   # [0 1 1 0]
```

### Run the tests

```sh
make tests_run
```

## Finding your way around the code

| Folder | Contents |
|---|---|
| `my_torch/` | The library: layers, activations, optimisers, training, saving |
| `analyzer/` | The chess part: reading positions, attacked squares, answers |
| `scripts/` | Data preparation, training, measurements, charts |
| `configs/` | One configuration per experiment |
| `tests/` | The tests |
| `docs/` | The detailed documentation |

Going further (in French): [architecture](docs/ARCHITECTURE.md) · [decisions](docs/DECISIONS.md) · [hyperparameters](docs/HYPERPARAMETERS.md) · [full technical reference](docs/TECHNIQUE.md)

## Limits

The network estimates, it does not calculate legal moves. Its most common mistake is to take a check for a checkmate, for example when a piece can still block.
