# Block V reinforcement learning

Training code for Block V (10x20 board, 7 four-block pieces and 3 five-block
pieces: FiveLine, Cross, U). It replaces the approach of the demo notebooks
(A2C on screenshots, one keypress per step) with:

1. **A fast simulator** (`engine.py`) that reproduces the Java server command
   by command, checked against the real server.
2. **One decision per piece** (`placements.py`): every resting place reachable
   with at most 3 server commands plus `drop`.
3. **Afterstate values**: score the board after each possible placement and
   pick the best. Pieces are uniform over 10 shapes, so averaging over the
   unknown next piece is exact.

Run everything from the repository root with the Anaconda Python
(`torch`, `numba`, `numpy`, `pillow`, `pytest`; nothing else to install).

## Check the simulator

```
python -m pytest tests                                  # ~30 s, starts the Java server
FIDELITY_COMMANDS=300000 python -m pytest tests/test_fidelity.py -s
```

`test_fidelity.py` sends the same random and sensible commands to the Java
server and the simulator and compares every response (game over, lines,
height, holes, next piece, and the board decoded from the screenshot).

## Train

```
# Stage 1: linear heuristic, cross-entropy method (about a minute)
python -m blockv_rl.train_cem --out runs/cem_1ply
# ... with look-ahead on the known next piece (slow: games get long)
python -m blockv_rl.train_cem --out runs/cem_2ply --lookahead 6 \
    --init runs/cem_1ply/best.npy --sigma 4 --noise 1 --population 64 \
    --elite 8 --games 12 --max-pieces 20000

# Stage 2: value network by self-play (centred rewards, double Q-learning)
python -m blockv_rl.train_value --out runs/value --blocks 4 \
    --teacher runs/cem_1ply/best.npy --minutes 90 --iters 100000000
# ... continue from the best checkpoint with a decaying learning rate
python -m blockv_rl.train_value --out runs/value_double2 \
    --init runs/value/best.pt --lr 1e-4 --lr-final 1e-5 --minutes 90 \
    --iters 100000000 --eval-every 1000 --eval-max-pieces 40000

# Stage 3: keep training while acting with expectimax search
python -m blockv_rl.train_value --out runs/search \
    --init runs/value_double2/best.pt --search-width 4 --lr 5e-5 \
    --lr-final 5e-6 --minutes 60 --iters 100000000
```

Training is not stable over long runs: the held-out score climbs, peaks and
then falls while the predicted values drift upward. `best.pt` is the
checkpoint with the highest held-out score, so use it rather than `last.pt`,
and restart from it to train further. Do not run evaluations on the same GPU
while training; they slow it several times over.

## Evaluate

```
python -m blockv_rl.evaluate linear runs/cem_2ply/best.npy --lookahead 6
python -m blockv_rl.evaluate net runs/value_double2/best.pt
python -m blockv_rl.evaluate net runs/search/best.pt --search-width 4

# On the real Java server (v0.9 jar), every response checked against the simulator
python -m blockv_rl.play_java net runs/search/best.pt --search-width 4 --games 100
```

`evaluate` uses the same held-out piece sequences for every agent.

## Results

Simulator, 200 held-out piece sequences, score = lines per game:

| Agent | Mean | Median |
|---|---|---|
| Heuristic, 1-ply (`runs/cem_1ply/best.npy`, 1,000 games) | 128 | |
| Heuristic, look-ahead 6 (`runs/cem_2ply/best.npy`) | 6,235 | 4,155 |
| Value net, no search (`runs/value_double2/best.pt`) | 10,974 | 8,070 |

With `--search-width 4` the value net is stronger still, but games are too
long to play out: capped at 50,000 pieces, 46 of 48 games were still alive
(3 of 48 for the look-ahead heuristic).

On the real Java server the value net scored 1,906 lines per game over 100
games capped at 5,000 pieces (simulator, same cap: 1,945), and all 1,007,767
responses matched the simulator. With search, 32 games capped at 3,000
pieces all reached the cap (219,567 responses checked).

Stage 3 (`runs/search`, 60 minutes) did not help: no-search play got worse
throughout the run. The best agent is the Stage 2 net with search at play
time.

## Files

| File | Purpose |
|---|---|
| `engine.py` | Port of `Shape.java` / `TetrisGame.java` and the server's request loop |
| `placements.py` | Reachable placements and the commands that carry them out |
| `java_env.py` | TCP client, server launcher, screenshot decoder |
| `features.py`, `linear.py`, `train_cem.py` | Stage 1 |
| `batch.py`, `model.py`, `agent.py`, `train_value.py` | Stages 2 and 3 |
| `evaluate.py`, `play_java.py` | Scoring in the simulator and on the Java server |

## Server behaviour worth knowing

- Every request is followed by one row of gravity, so a placement costs
  1 to 4 requests. A piece that locks by gravity (not by `drop`) needs one
  more request before the next piece appears.
- `move X` jumps: only the destination is checked.
- Rotation has no wall kicks, and some pieces (T, for one) cannot rotate on
  the spawn row because a block would leave the top of the board.
- Line clears never empty the top row; its content is duplicated downward.
- The server sends each response in several small writes. Without
  `TCP_QUICKACK` on the client every request takes about 40 ms.
