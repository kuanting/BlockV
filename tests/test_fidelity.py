"""Differential test: the Python engine against the real Java server.

The same commands go to both. The server's pieces are random and cannot be
seeded, so the simulator is fed the piece ids the server reports.
"""

import os

import numpy as np

from blockv_rl import engine as E
from blockv_rl.java_env import JavaClient

N_COMMANDS = int(os.environ.get("FIDELITY_COMMANDS", 20000))
N_STYLES = 4


def random_command(rng, style):
    """`style` shifts the mix so games reach different kinds of position."""
    u = rng.random()
    p_drop = (0.15, 0.4, 0.02)[style]
    if u < p_drop:
        return E.CMD_DROP, 0, 1
    if u < p_drop + 0.01:
        return E.CMD_NEW_PIECE, int(rng.integers(0, E.NUM_SHAPES + 2)), 1
    if u < p_drop + 0.4:
        return E.CMD_ROTATE, int(rng.integers(0, 2)), int(rng.integers(1, 4))
    span = (9, 3, 9)[style]
    return E.CMD_MOVE, int(rng.integers(-span, span + 1)), 1


def tidy_commands(rng, game):
    """Rotate, move, drop: the best of 40 random tries in the simulator.

    Play that clears lines, so line removal and tall stacks get tested.
    """
    best, best_score = None, None
    for _ in range(40):
        cmds = [(E.CMD_ROTATE, int(rng.integers(0, 2)), int(rng.integers(0, 4))),
                (E.CMD_MOVE, int(rng.integers(-6, 4)), 1),
                (E.CMD_DROP, 0, 1)]
        rows, st = game.rows.copy(), game.st.copy()
        for cmd, a, b in cmds:
            E.command(rows, st, cmd, a, b, 1)
        score = (10 * int(st[E.LINES]) - 4 * E.count_holes(rows)
                 - E.stack_height(rows))
        if best is None or score > best_score:
            best, best_score = cmds, score
    if rng.random() < 0.05:      # now and then a stray command in between
        best.insert(int(rng.integers(0, 3)), random_command(rng, 0))
    return best


def check(game, resp, context):
    assert resp.game_over == game.game_over, context
    assert resp.lines == game.lines, context
    assert resp.height == E.stack_height(game.rows), context
    assert resp.holes == E.count_holes(game.rows), context
    assert resp.next_id == game.reported_next, context
    drawn = resp.piece_grid() != 0
    assert np.array_equal(drawn, E.occupancy(game.rows, game.st)), context


def test_engine_matches_java_server(java_server):
    rng = np.random.default_rng(0)
    client = JavaClient()
    game = E.Game()
    sent = games = total_lines = 0
    while sent < N_COMMANDS:
        resp = client.send(E.CMD_START)
        # After "start" the board is empty, so every drawn cell is the
        # current piece and its colour gives the piece id.
        ids = np.unique(resp.piece_grid())
        first = int(ids[ids != 0][0])
        game.start(first, resp.next_id)
        history = [f"start (piece {first})"]
        check(game, resp, history)
        style = games % N_STYLES
        games += 1
        queue = []
        # The comparison stops at game over: the server then hides its next
        # piece, so the simulator can no longer be fed the same pieces.
        while sent < N_COMMANDS and not game.game_over:
            if not queue:
                queue = (tidy_commands(rng, game) if style == 3
                         else [random_command(rng, style)])
            cmd, a, b = queue.pop(0)
            resp = client.send(cmd, a, b)
            sent += 1
            # If this request deals a piece, the server's new next piece is
            # the one it reports in this response.
            game.send(cmd, a, b, new_next=resp.next_id)
            history.append((cmd, a, b))
            check(game, resp, history[-12:])
        total_lines += game.lines
    client.close()
    print(f"{sent} commands, {games} games, {total_lines} lines cleared")
    assert total_lines > N_COMMANDS // 500     # line clears were exercised
