## Evaluation

Your score is the **mean number of lines cleared per game over 100 test
games**. Higher is better.

**Your test games.** The pieces of your 100 games are fixed by your student id
and the course code `BLOCKV-2026`. They are the same every time you create a
submission, and different from every other student's games.

**How a submission is scored.** The scorer does not run your agent and does
not trust any number in your file. It replays your commands, on your pieces,
in a copy of the game, and counts the lines itself.

- A game ends when the board is full.
- A game also stops counting after **10,000 commands** (about 4,400 pieces),
  so one game can score at most about 1,900 lines.
- A game stops counting at the first entry that is not a valid command.
- A game that is missing from the file scores 0.

**Leaderboard.** During the competition the leaderboard shows your mean over
30 of the 100 games. The final ranking uses the other 70.

## Submission file

One row per game, 101 lines including the header:

```
game_id,student_id,commands
0,B12345678,r0 m-2 d m3 d r1x2 m1 d ...
1,B12345678,m4 d r0 d ...
...
99,B12345678,d m-1 d ...
```

- `game_id`: 0 to 99.
- `student_id`: your own id, the same on every row.
- `commands`: what the agent sent, separated by spaces.

| Token | Command sent to the game | Meaning |
|---|---|---|
| `m3`, `m-2` | `move 3`, `move -2` | shift the piece 3 columns right, 2 columns left |
| `r0` | `rotate 0` | rotate right once |
| `r1x2` | `rotate 1 2` | rotate left twice |
| `d` | `drop` | drop the piece |

As in the real game, the piece falls one row after every command.

`make_submission` in the tutorial notebooks writes this file for any agent
with an `act(env)` method. You do not need to write it by hand.

A submission is rejected if rows carry different student ids, if the student
id is not on the class list, or if a `game_id` appears twice.
