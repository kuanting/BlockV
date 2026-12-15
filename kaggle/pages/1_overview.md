## Overview

Block V is Tetris with extra pieces. The board is 10 columns by 20 rows. There
are ten pieces: the seven classic four-block pieces, plus three five-block
pieces. Each piece is drawn uniformly at random, and you can see one piece
ahead.

![A trained agent playing Block V](https://raw.githubusercontent.com/kuanting/BlockV/main/docs/demo.gif)

*A trained agent playing on the game server.*

The three five-block pieces are a line of five, a cross and a U:

![Line of five, cross and U](https://raw.githubusercontent.com/kuanting/BlockV/main/docs/pieces_five.png)

Your task is to **train an agent with reinforcement learning** that clears as
many lines as possible before the board fills up.

## How to start

Two tutorial notebooks train a working agent from scratch. Open either one in
Colab (choose a GPU runtime) and run all cells:

- [Policy gradient: REINFORCE and PPO](https://colab.research.google.com/github/kuanting/BlockV/blob/main/tutorials/01_policy_gradient.ipynb)
- [Value learning: TD(0) and deep TD](https://colab.research.google.com/github/kuanting/BlockV/blob/main/tutorials/02_td_value.ipynb)

The code is at <https://github.com/kuanting/BlockV>. The notebooks install it
themselves; nothing needs to be uploaded to Colab.

Each notebook ends with a list of experiments to try. Improve on the tutorial
agents: change the network, the features, the reward, the training schedule,
or combine the two methods.

## What you submit

You do not upload a model. You upload a **replay file**: the commands your
agent sent in 100 test games. The section "Make your submission" in each
notebook writes it for you:

```python
from blockv_rl.replay import make_submission

STUDENT_ID = "..."               # your own student id
COURSE_CODE = "BLOCKV-2026"

make_submission(agent, STUDENT_ID, COURSE_CODE, path="submission.csv")
```

Download `submission.csv` from Colab and upload it here. The number printed
by `make_submission` is the mean over all 100 games; the leaderboard shows
the mean over part of them, so the two will differ a little.
