# Scoring the Block V homework from replay files

Students do not hand in a model for us to run. They hand in a **replay
file**: the commands their agent sent in 100 fixed games. The grader replays
those commands in the simulator and counts the lines. Scoring one student
takes between 0.2 and 2 seconds on one CPU core, with no GPU.

## How it works

- **Test games.** Game `g` (0 to 99) of a student uses the seed
  `student_seed(student id, course code) + g`. The seed fixes the pieces.
  Students cannot choose their games, and no two students have the same ones,
  so a replay file is useless to anyone else.
- **Submission.** `submission.csv` with columns `game_id, student_id, commands`.
  `commands` is a space-separated list: `m3` (move 3), `m-2`, `r0` (rotate 0),
  `r1x2` (rotate 1, twice), `d` (drop).
- **Score.** Mean lines per game over the 100 games. A game stops counting at
  game over, at the first token that is not a command, or after 10,000
  commands (about 4,400 pieces, at most about 1,900 lines).
- **Nothing in the file is trusted.** Lines are counted by the replay, never
  read from the file.

Students create the file with the last-but-one section of either tutorial
notebook:

```python
from blockv_rl.replay import make_submission
make_submission(agent, STUDENT_ID, COURSE_CODE, path="submission.csv")
```

## Scoring without Kaggle

Collect the files any way you like, then:

```
python -m blockv_rl.replay score submissions/*.csv \
    --course-code BLOCKV-2026 --roster roster.txt
```

`roster.txt` has one valid student id per line. One line is printed per file
(mean, median, min, max), or `REJECTED` with the reason.

## Scoring on Kaggle (community competition)

Not yet tried on Kaggle itself. The metric file has been run as a standalone
module on this machine only. Check these three points when you create the
competition: that custom Python metrics are available to you, the metric's
time limit, and the size limit for a submission file (ours are up to about
3 MB).

1. Create the files:
   ```
   python kaggle/make_competition_files.py --course-code BLOCKV-2026 \
       --roster roster.txt --out kaggle/files
   ```
   Without `--roster` any student id is accepted; add the roster when you
   have it and upload the new `solution.csv`. The placeholder id `B00000000`
   used by the sample submission is always accepted.
2. On Kaggle, create a community competition. The texts for its pages are in
   `kaggle/pages/` (title, overview, evaluation, data, rules); they assume
   the course code `BLOCKV-2026`. Upload `solution.csv` as the
   solution file and `sample_submission.csv` as the sample submission. The
   row id column is `game_id`; the `Usage` column splits the 100 games into
   30 public and 70 private.
3. Choose a custom metric and paste the whole of `blockv_metric.py` into the
   metric notebook. Its entry point is
   `score(solution, submission, row_id_column_name)`; higher is better.
   The file needs only the Python standard library and pandas.
4. Publish the course code to the students. Do **not** publish
   `solution.csv` (it contains the class list).
5. After the deadline, confirm for each final submission that the
   `student_id` in the file belongs to the account that submitted it (see
   below).

The leaderboard shows the mean over the public games during the homework and
the mean over the private games at the end. Both are games the student has
already played; the split only limits how precisely the final score can be
read off the public leaderboard.

## What this does and does not prevent

Prevented:

- **Faked scores.** The replay decides the score.
- **Picking lucky games.** The 100 games are fixed by the student id.
- **Copying a classmate's file.** Under another id the pieces are different;
  a copied replay scores a small fraction of the original (covered by a test).
- **Ids that are not on the class list.** Rejected by the scorer (when a
  roster is given).

Not prevented by the file alone:

- **Using a classmate's id** in the hope of luckier games. The same agent
  scores differently on different students' games: for the tuned heuristic,
  40 different ids gave means from 101 to 134 (standard deviation 7%). Hence
  step 5 above.
- **Using knowledge of the coming pieces.** A student can compute their own
  test seeds, so a program could search each game knowing what comes next,
  with no learning involved. Three safeguards, in order of cost:
  1. the 10,000-command cap keeps any score bounded;
  2. require the training notebook with the submission, and state the rule
     (the agent sees the board, the current piece and the next piece only;
     no training or tuning on the 100 test games);
  3. spot-check: for the top few submissions, or a random few, run the
     student's agent on a different course code and compare. An honest agent
     scores about the same (within the 7% above); a program that memorised
     or searched its test games does not.

Fairness note: because students play different games, two equally good
agents can differ by several percent. If ranks matter more than grades,
use the same course-code-derived seeds for everybody instead (one shared id);
the price is that replay files can then be copied.

## Reference scores under this scoring

100 games for one demo id, 10,000-command cap:

| Agent | Mean lines per game | File size | Time to score |
|---|---|---|---|
| Drops every piece where it appears (sample submission) | 0 | — | — |
| Tuned heuristic (`runs/cem_1ply/best.npy`) | 129 | 0.23 MB | 0.16 s |
| Long-run value network, no search (`runs/value_double2/best.pt`) | 1,691 | 2.67 MB | 2.1 s |

The tutorial agents fall between the last two rows. The strongest agent is
already near the cap (its best game reached 1,924 lines), so raise
`--max-commands` if you expect students to get that far.
