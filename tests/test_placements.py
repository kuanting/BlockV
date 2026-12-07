"""Placements must be exactly what their commands do in the command engine."""

import numpy as np

from blockv_rl import engine as E
from blockv_rl import placements as P


def play_random_games(n_decisions, seed, on_decision):
    rng = np.random.default_rng(seed)
    ws = P.Workspace()
    done = 0
    while done < n_decisions:
        game = E.Game()
        game.start(int(rng.integers(1, E.NUM_SHAPES + 1)),
                   int(rng.integers(1, E.NUM_SHAPES + 1)))
        while done < n_decisions and not game.game_over:
            st = game.st
            assert st[E.ROT] == 0 and st[E.X] == E.SPAWN_X and not st[E.FINISHED]
            n = ws.enumerate(game.rows, int(st[E.CUR]), int(st[E.Y]))
            assert 0 < n <= P.MAX_PLACEMENTS
            on_decision(game, ws, n, rng)
            done += 1
            # Follow a placement that keeps the stack low most of the time,
            # so games last and boards get busy.
            heights = [E.stack_height(ws.rows[i]) + E.count_holes(ws.rows[i])
                       for i in range(n)]
            i = int(np.argmin(heights)) if rng.random() < 0.8 else int(rng.integers(n))
            for cmd, a, b in ws.commands(i):
                game.send(cmd, a, b, new_next=int(rng.integers(1, E.NUM_SHAPES + 1)))


def test_commands_reproduce_every_placement():
    counts = []

    def check(game, ws, n, rng):
        counts.append(n)
        boards = set()
        for i in range(n):
            rows, st = game.rows.copy(), game.st.copy()
            cmds = ws.commands(i)
            assert len(cmds) <= ws.max_cmds + 2
            for cmd, a, b in cmds:
                E.command(rows, st, cmd, a, b, 1)
            assert np.array_equal(rows, ws.rows[i])
            assert st[E.LINES] - game.st[E.LINES] == ws.info[i, P.I_LINES]
            # The next piece has been dealt and nothing else has happened.
            assert st[E.OVER] or (st[E.CUR] == game.st[E.NEXT]
                                  and st[E.Y] == E.SPAWN_Y[st[E.CUR]]
                                  and st[E.X] == E.SPAWN_X and st[E.ROT] == 0
                                  and not st[E.FINISHED])
            assert bool(st[E.OVER]) == (not P.can_spawn(rows, int(game.st[E.NEXT])))
            # Two placements may only give the same board if lines were
            # cleared (the cleared rows can hide the difference).
            key = rows.tobytes() if ws.info[i, P.I_LINES] == 0 else i
            assert key not in boards
            boards.add(key)

    play_random_games(3000, 1, check)
    print(f"placements per decision: mean {np.mean(counts):.1f}, max {max(counts)}")


def test_open_board_placement_counts():
    """On an empty board every orientation reaches every column."""
    ws = P.Workspace()
    rows = np.zeros(E.H, np.uint16)
    expected = {1: 17, 2: 17, 3: 17, 4: 34, 5: 9, 6: 34, 7: 34,
                8: 16, 9: 8, 10: 34}
    for p, want in expected.items():
        assert ws.enumerate(rows, p, int(E.SPAWN_Y[p])) == want, E.PIECE_NAMES[p]
