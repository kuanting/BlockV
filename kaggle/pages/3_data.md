## Data

There is no training set. Training data comes from playing the game: the
`blockv_rl` package contains a fast simulator that deals random pieces, and
the tutorial notebooks show how to train with it.

- Code and notebooks: <https://github.com/kuanting/BlockV>
- Install: `pip install git+https://github.com/kuanting/BlockV`

## Files

- **sample_submission.csv**: a file in the correct format for the placeholder
  id `B00000000`. Every piece is dropped where it appears, so it scores 0. It
  shows the format only; your own file must carry your own student id.

## The game in brief

- Board: 10 columns, 20 rows.
- Pieces: Z, S, line of four, T, square, L, mirrored L, line of five, cross,
  U. Each new piece is one of the ten with equal probability.
- You see the current piece and the next piece.
- Commands: `move`, `rotate`, `drop`. After every command the piece falls one
  row.
- The game ends when a new piece does not fit.
