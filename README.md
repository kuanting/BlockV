# Block V reinforcement learning

Block V is Tetris on a 10 x 20 board with ten pieces: the seven classic
four-block pieces plus a line of five, a cross and a U. This repository has a
fast Python copy of the game, two tutorial notebooks that train agents for
it, and a way to score homework from replay files.

## Tutorials

| Notebook | Method | Open in Colab |
|---|---|---|
| `tutorials/01_policy_gradient.ipynb` | REINFORCE, then PPO actor-critic | [open](https://colab.research.google.com/github/kuanting/BlockV/blob/main/tutorials/01_policy_gradient.ipynb) |
| `tutorials/02_td_value.ipynb` | Linear TD(0), then deep TD learning | [open](https://colab.research.google.com/github/kuanting/BlockV/blob/main/tutorials/02_td_value.ipynb) |

On Colab, choose a GPU runtime. The first code cell of each notebook installs
this package, so nothing needs to be uploaded. See `tutorials/README.md`.

## Using the package elsewhere

```
pip install git+https://github.com/kuanting/BlockV
```

or, to work on the code:

```
git clone https://github.com/kuanting/BlockV
cd BlockV
pip install -e .
pytest tests          # the server tests need Java 11 or newer
```

## What is where

- `blockv_rl/`: the simulator (`engine.py`, `batch.py`), the list of possible
  placements, agents, training scripts, the client for the Java game server
  and the replay scorer. The server jar is in `blockv_rl/server/`. See
  `blockv_rl/README.md`.
- `tutorials/`: the two notebooks, saved with their outputs.
- `kaggle/`: how homework is scored from replay files, with or without
  Kaggle. See `kaggle/README.md`.
- `tests/`: checks of the simulator against the Java server, and of the
  replay scorer against the simulator.
