"""Placement-level view of the game: one decision per piece.

`enumerate_placements` lists every distinct resting place the current piece
can reach with at most `max_cmds` server commands followed by `drop`. It
searches the real command semantics (each command costs one row of gravity,
`move` jumps and only checks its destination, rotation has no wall kicks),
so every placement it returns can be replayed on the Java server with the
commands from `placement_commands`.
"""

import numpy as np
from numba import njit

from .engine import (CMD_DROP, CMD_MOVE, CMD_ROTATE, H, NBLOCKS,
                     NUM_PIECE_IDS, PX, PY, SPAWN_X, SPAWN_Y, SQUARE, W,
                     drop_y, fits, lock_piece)

MAX_CMDS = 3           # commands before the final drop
MAX_PLACEMENTS = 96    # upper bound on distinct placements of one piece

# out_info columns
(I_ROT, I_X, I_Y, I_LINES, I_LEVEL, I_SRC_ROT, I_SRC_X, I_KIND,
 I_CMD, I_A, I_B) = range(11)
INFO_SIZE = 11
KIND_DROP, KIND_LOCK = 0, 1


def _build_canonical():
    """Rotation states that cover the same cells share a canonical id.

    cells(p, r, x, y) is fixed by (CANON[p, r], x + ANCHOR_X[p, r],
    y - ANCHOR_Y[p, r]), which is what placements are de-duplicated on.
    """
    canon = np.zeros((NUM_PIECE_IDS, 4), np.int8)
    ax = np.zeros((NUM_PIECE_IDS, 4), np.int8)
    ay = np.zeros((NUM_PIECE_IDS, 4), np.int8)
    for p in range(NUM_PIECE_IDS):
        seen = []
        for r in range(4):
            n = NBLOCKS[p]
            xs, ys = PX[p, r, :n].astype(int), PY[p, r, :n].astype(int)
            ax[p, r], ay[p, r] = xs.min(), ys.max()
            shape = frozenset(zip(xs - xs.min(), ys.max() - ys))
            if shape not in seen:
                seen.append(shape)
            canon[p, r] = seen.index(shape)
    return canon, ax, ay


CANON, ANCHOR_X, ANCHOR_Y = _build_canonical()


@njit(cache=True)
def _add(rows, p, r, x, y, level, src_r, src_x, kind, cmd, a, b,
         visited, out_rows, out_info, n):
    if kind == KIND_DROP:
        y = drop_y(rows, p, r, x, y)
    c = CANON[p, r]
    cx = x + ANCHOR_X[p, r]
    cy = y - ANCHOR_Y[p, r]
    if visited[c, cx, cy] or n >= out_rows.shape[0]:
        return n
    visited[c, cx, cy] = True
    out_rows[n, :] = rows
    lines = lock_piece(out_rows[n], p, r, x, y)
    info = out_info[n]
    info[I_ROT] = r
    info[I_X] = x
    info[I_Y] = y
    info[I_LINES] = lines
    info[I_LEVEL] = level
    info[I_SRC_ROT] = src_r
    info[I_SRC_X] = src_x
    info[I_KIND] = kind
    info[I_CMD] = cmd
    info[I_A] = a
    info[I_B] = b
    return n + 1


@njit(cache=True)
def _after_command(rows, p, r2, x2, y, level, r, x, cmd, a, b, nxt, parent,
                   visited, out_rows, out_info, n):
    """Gravity after a command: the piece moves down a row or locks."""
    if fits(rows, p, r2, x2, y - 1):
        if not nxt[r2, x2]:
            nxt[r2, x2] = True
            par = parent[level + 1, r2, x2]
            par[0] = r
            par[1] = x
            par[2] = cmd
            par[3] = a
            par[4] = b
        return n
    return _add(rows, p, r2, x2, y, level, r, x, KIND_LOCK, cmd, a, b,
                visited, out_rows, out_info, n)


@njit(cache=True)
def enumerate_placements(rows, p, y0, max_cmds, out_rows, out_info, parent):
    """Placements of piece p, which is at (rotation 0, SPAWN_X, y0).

    out_rows[i] is the board after placement i (lines already cleared) and
    out_info[i] describes it. `parent` (shape [max_cmds + 1, 4, W, 5]) is
    scratch space that `placement_commands` reads to rebuild the commands.
    Returns the number of placements.
    """
    visited = np.zeros((4, W + 4, H + 4), np.bool_)
    cur = np.zeros((4, W), np.bool_)
    nxt = np.zeros((4, W), np.bool_)
    cur[0, SPAWN_X] = True
    n = 0
    y = y0
    for level in range(max_cmds + 1):
        nxt[:, :] = False
        for r in range(4):
            for x in range(W):
                if not cur[r, x]:
                    continue
                n = _add(rows, p, r, x, y, level, r, x, KIND_DROP, CMD_DROP,
                         0, 0, visited, out_rows, out_info, n)
                if level == max_cmds:
                    continue
                # move: any column where the piece fits; a blocked move and
                # "move 0" both leave it in place.
                for x2 in range(W):
                    if x2 == x or fits(rows, p, r, x2, y):
                        n = _after_command(rows, p, r, x2, y, level, r, x,
                                           CMD_MOVE, x2 - x, 1, nxt, parent,
                                           visited, out_rows, out_info, n)
                if p == SQUARE:
                    continue
                # rotate direction d, t times; each turn can fail on its own
                for d in range(2):
                    step = 3 if d == 1 else 1
                    r2 = r
                    for t in range(1, 4):
                        r3 = (r2 + step) % 4
                        if fits(rows, p, r3, x, y):
                            r2 = r3
                        if r2 != r:
                            n = _after_command(rows, p, r2, x, y, level, r, x,
                                               CMD_ROTATE, d, t, nxt, parent,
                                               visited, out_rows, out_info, n)
        cur, nxt = nxt, cur
        y -= 1
    return n


def placement_commands(info, parent):
    """Server commands (cmd, a, b) that carry out one placement.

    Must be called before the next `enumerate_placements` reuses `parent`.
    The last command always leaves the server with the next piece dealt.
    """
    cmds = []
    level, r, x = int(info[I_LEVEL]), int(info[I_SRC_ROT]), int(info[I_SRC_X])
    while level > 0:
        pr, px, cmd, a, b = (int(v) for v in parent[level, r, x])
        cmds.append((cmd, a, b))
        r, x = pr, px
        level -= 1
    cmds.reverse()
    if info[I_KIND] == KIND_DROP:
        cmds.append((CMD_DROP, 0, 1))
    else:
        # The piece locks by gravity after this command. The server deals the
        # next piece only on the following request, so send one that does
        # nothing.
        cmds.append((int(info[I_CMD]), int(info[I_A]), int(info[I_B])))
        cmds.append((CMD_MOVE, 0, 1))
    return cmds


class Workspace:
    """Buffers for one `enumerate_placements` call."""

    def __init__(self, max_cmds=MAX_CMDS):
        self.max_cmds = max_cmds
        self.rows = np.zeros((MAX_PLACEMENTS, H), np.uint16)
        self.info = np.zeros((MAX_PLACEMENTS, INFO_SIZE), np.int32)
        self.parent = np.zeros((max_cmds + 1, 4, W, 5), np.int32)

    def enumerate(self, rows, piece, y0):
        return enumerate_placements(rows, piece, y0, self.max_cmds,
                                    self.rows, self.info, self.parent)

    def commands(self, i):
        return placement_commands(self.info[i], self.parent)


@njit(cache=True)
def spawn_y(p, first_piece):
    """Row of a new piece when the agent first gets to act on it.

    The first piece of a game has already fallen one row, because the
    server runs gravity after the "start" request.
    """
    return SPAWN_Y[p] - 1 if first_piece else SPAWN_Y[p]


@njit(cache=True)
def can_spawn(rows, p):
    """False means the game is over when piece p is dealt."""
    return fits(rows, p, 0, SPAWN_X, SPAWN_Y[p])
