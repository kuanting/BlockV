"""Rule checks that need no Java server (ported from TetrisTest.java)."""

import numpy as np

from blockv_rl import engine as E
from blockv_rl.batch import BatchEnv
from blockv_rl.features import BCTS_START
from blockv_rl.linear import evaluate_linear, rand_piece, _GOLDEN, _MIX1


def test_block_counts_and_rotation():
    for p in range(1, E.NUM_PIECE_IDS):
        n = E.NBLOCKS[p]
        assert n == (4 if p <= 7 else 5)
        for r in range(4):
            cells = {(int(E.PX[p, r, i]), int(E.PY[p, r, i])) for i in range(n)}
            assert len(cells) == n
            assert (0, 0) in cells


def test_two_flat_five_lines_clear_one_row():
    game = E.Game()
    game.start(8, 8)                       # FiveLine now, FiveLine next
    for dx in (-4, 1):
        game.send(E.CMD_ROTATE, 1, 1, new_next=8)
        game.send(E.CMD_MOVE, dx, 1, new_next=8)
        game.send(E.CMD_DROP, new_next=8)
    assert game.lines == 1
    assert not game.rows.any()


def test_game_over_when_stack_reaches_the_top():
    game = E.Game()
    game.start(5, 5)
    drops = 0
    while not game.game_over:
        game.send(E.CMD_DROP, new_next=5)
        drops += 1
    assert drops == 10                     # ten 2-high squares fill 20 rows
    assert game.lines == 0
    assert game.reported_next == 0


def test_top_row_survives_a_line_clear():
    rows = np.zeros(E.H, np.uint16)
    rows[0] = E.FULL_ROW
    rows[E.H - 1] = 0b101
    assert E.remove_full_lines(rows) == 1
    assert rows[E.H - 1] == 0b101 and rows[E.H - 2] == 0b101


def test_batch_env_deals_the_same_pieces_as_the_linear_runner():
    seed = 1234
    env = BatchEnv(1, seeds=np.array([seed]), auto_reset=False)
    rng = np.zeros(1, np.uint64)
    with np.errstate(over="ignore"):
        rng[0] = np.uint64(seed) * _MIX1 + _GOLDEN
    assert env.cur[0] == rand_piece(rng, 0, E.NUM_SHAPES)
    assert env.nxt[0] == rand_piece(rng, 0, E.NUM_SHAPES)


def test_linear_runner_is_deterministic():
    seeds = np.arange(8)
    a = evaluate_linear(BCTS_START, seeds, max_pieces=300)
    b = evaluate_linear(BCTS_START, seeds, max_pieces=300)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[0].sum() > 0
