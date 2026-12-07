# Block V reinforcement-learning tutorials

Two worked examples that train an agent for Block V. Each one writes the
algorithm out in the notebook; the game simulator, the list of possible
placements and the Java client come from the `blockv_rl` package next door.

| Notebook | Method | Training time here |
|---|---|---|
| `01_policy_gradient.ipynb` | REINFORCE (linear policy), then PPO actor-critic (small conv net) | 1 min + 12 min |
| `02_td_value.ipynb` | TD(0) with a linear value function, then deep TD with replay and a target network | 20 s + 12 min |

Both are saved with their outputs, so they can be read without running.

## Running

**On Colab or Kaggle:** open the notebook, choose a GPU runtime and run all
cells. The first code cell installs the `blockv_rl` package from GitHub, so
nothing needs to be uploaded and nothing is lost when the session ends
except the files the notebook writes (`submission.csv`, the GIF): download
those.

**On your own machine:**

```
cd tutorials
jupyter notebook            # or: jupyter lab
```

Needs `numpy`, `numba`, `torch`, `matplotlib`, `pillow`, `pandas` and
Jupyter. The linear parts run on a CPU in about a minute. The
neural-network parts are meant for a GPU. One section of each notebook plays
100 games on the Java server and needs Java 11 or newer; the server jar
comes with the package and is started by the notebook.

The first run compiles the simulator with Numba, which takes a minute or so.

## Results of the saved runs

Mean lines per game, 100 games each. Results change a little from run to run.

| Agent | Simulator (fixed test games) | Java server |
|---|---|---|
| Random placements | 0 | |
| Tuned heuristic (cross-entropy method, not RL) | 133 | |
| REINFORCE, linear policy | 89 | |
| PPO, conv net | 138 | 151 |
| Linear TD(0) | 38 | |
| Deep TD | 562 | 520 |

Every reply from the Java server matched the simulator's prediction in both
notebooks. The simulator and server columns use different random pieces, and
single games vary a lot, so the two columns are not expected to agree exactly.

The "tuned heuristic" row and section 8 of the TD notebook use files from
`runs/` (results of longer runs, see `blockv_rl/README.md`). Those files are
not in the public repository; without them the notebooks skip these parts.

## Homework submission

The section "Make your submission" near the end of each notebook plays the
student's 100 test games (fixed by student id and course code) and writes
`submission.csv`, a replay of the commands the agent sent. The grader scores
that file by replaying it; no model is run. In the saved runs the demo id
scored 133 (PPO) and 534 (deep TD). See `kaggle/README.md` for how grading
works and how to host it.
