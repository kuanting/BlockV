"""Command-level port of the Block V Java engine.

This mirrors Final_tetris_RL/TetrisTCP/src/org/aiotlab/{Shape,TetrisGame}.java
and the request loop of TetrisMTServer.java, one server request per call to
`command`. It is a literal port: the odd corners of the Java code (ghost
pieces after a lock, the top row surviving a line clear) are reproduced on
purpose so that an agent trained here behaves the same on the real server.

Board: `rows[y]` is a bitmask of row y, bit x set = occupied. y = 0 is the
bottom row. A piece cell is at (cur_x + px, cur_y - py).
"""

import numpy as np
from numba import njit

W = 10
H = 20
FULL_ROW = (1 << W) - 1
SPAWN_X = W // 2 + 1

# Block coordinates {x, y} per piece, same order and ids as Shape.Tetrominoe.
_COORDS = [
    [(0, 0)],                                          # 0 NoShape
    [(0, -1), (0, 0), (-1, 0), (-1, 1)],               # 1 Z
    [(0, -1), (0, 0), (1, 0), (1, 1)],                 # 2 S
    [(0, -1), (0, 0), (0, 1), (0, 2)],                 # 3 Line
    [(-1, 0), (0, 0), (1, 0), (0, 1)],                 # 4 T
    [(0, 0), (1, 0), (0, 1), (1, 1)],                  # 5 Square
    [(-1, -1), (0, -1), (0, 0), (0, 1)],               # 6 L
    [(1, -1), (0, -1), (0, 0), (0, 1)],                # 7 Mirrored L
    [(0, -2), (0, -1), (0, 0), (0, 1), (0, 2)],        # 8 Five in a row
    [(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)],        # 9 Cross
    [(-1, -1), (-1, 0), (0, 0), (1, 0), (1, -1)],      # 10 U
    [(-1, 0), (0, 0), (0, -1), (0, -2), (1, 0)],       # 11 Large T (off in v0.9)
    [(-1, -1), (0, -1), (0, 0), (0, 1), (1, 1)],       # 12 Large Z (off in v0.9)
    [(-1, 1), (0, 1), (0, 0), (0, -1), (1, -1)],       # 13 Large S (off in v0.9)
]
PIECE_NAMES = ["None", "Z", "S", "Line", "T", "Square", "L", "MirroredL",
               "FiveLine", "Cross", "U", "LargeT", "LargeZ", "LargeS"]
NUM_PIECE_IDS = len(_COORDS)
NUM_SHAPES = 10          # pieces 1..NUM_SHAPES are dealt by the v0.9 server
SQUARE = 5
MAX_BLOCKS = 5


def _build_tables():
    px = np.zeros((NUM_PIECE_IDS, 4, MAX_BLOCKS), np.int8)
    py = np.zeros((NUM_PIECE_IDS, 4, MAX_BLOCKS), np.int8)
    nb = np.zeros(NUM_PIECE_IDS, np.int8)
    for p, cells in enumerate(_COORDS):
        nb[p] = len(cells)
        cur = list(cells)
        for r in range(4):
            for i, (x, y) in enumerate(cur):
                px[p, r, i] = x
                py[p, r, i] = y
            if p != SQUARE:                  # rotateRight: (x, y) -> (-y, x)
                cur = [(-y, x) for (x, y) in cur]
    return px, py, nb


PX, PY, NBLOCKS = _build_tables()
# Rotation state r is the spawn shape after r calls to Shape.rotateRight().
# rotateLeft() is the inverse, so it moves r to r - 1.
MIN_Y = np.array([PY[p, 0, :NBLOCKS[p]].min() for p in range(NUM_PIECE_IDS)],
                 np.int8)
SPAWN_Y = (H - 1 + MIN_Y).astype(np.int8)

# Game state vector `st` (int32).
CUR, ROT, X, Y, NEXT, FINISHED, OVER, STARTED, LINES = range(9)
ST_SIZE = 9

# Commands.
CMD_START, CMD_MOVE, CMD_ROTATE, CMD_DROP, CMD_NEW_PIECE = range(5)


@njit(cache=True)
def fits(rows, p, r, x, y):
    """TetrisGame.tryMove without the side effect."""
    for i in range(NBLOCKS[p]):
        cx = x + PX[p, r, i]
        cy = y - PY[p, r, i]
        if cx < 0 or cx >= W or cy < 0 or cy >= H:
            return False
        if (rows[cy] >> cx) & 1:
            return False
    return True


@njit(cache=True)
def remove_full_lines(rows):
    """TetrisGame.removeFullLines, including its top-row behaviour.

    Rows are scanned from the top. A full row is replaced by the rows above
    it, but row H-1 is never emptied, so its content is duplicated, and a
    full top row is counted without being removed.
    """
    n = 0
    for i in range(H - 1, -1, -1):
        if rows[i] == FULL_ROW:
            n += 1
            for k in range(i, H - 1):
                rows[k] = rows[k + 1]
    return n


@njit(cache=True)
def lock_piece(rows, p, r, x, y):
    """Write the piece into the board and clear lines. Returns lines cleared.

    Piece 0 (NoShape) writes an empty cell, as the Java code does.
    """
    for i in range(NBLOCKS[p]):
        cx = x + PX[p, r, i]
        cy = y - PY[p, r, i]
        if p == 0:
            rows[cy] &= ~(1 << cx)
        else:
            rows[cy] |= (1 << cx)
    return remove_full_lines(rows)


@njit(cache=True)
def drop_y(rows, p, r, x, y):
    """Lowest y the piece reaches by falling straight down from (x, y)."""
    while y > 0 and fits(rows, p, r, x, y - 1):
        y -= 1
    return y


@njit(cache=True)
def _piece_dropped(rows, st):
    n = lock_piece(rows, st[CUR], st[ROT], st[X], st[Y])
    if n > 0:
        st[LINES] += n
        st[CUR] = 0          # curPiece.setShape(NoShape)
        st[ROT] = 0
    st[FINISHED] = 1


@njit(cache=True)
def _init_piece(rows, st):
    st[ROT] = 0
    st[X] = SPAWN_X
    st[Y] = SPAWN_Y[st[CUR]]
    if not fits(rows, st[CUR], 0, st[X], st[Y]):
        st[CUR] = 0
        st[STARTED] = 0
        st[OVER] = 1


@njit(cache=True)
def command(rows, st, cmd, a, b, new_next):
    """One server request: parseRequest(line) followed by TetrisGame.update().

    cmd/a/b: CMD_START | CMD_MOVE dx | CMD_ROTATE direction times | CMD_DROP |
    CMD_NEW_PIECE id. `new_next` is the piece that becomes the next piece if
    this request deals one (the Java code draws it at random). Returns True
    if `new_next` was used.
    """
    used = False
    if cmd == CMD_START:
        st[STARTED] = 1
        st[OVER] = 0
        st[FINISHED] = 0
        rows[:] = 0
        # start() draws two pieces: pickNextPiece(), then newPiece() takes it
        # and draws again. The caller supplies the first one in st[NEXT].
        st[CUR] = st[NEXT]
        st[NEXT] = new_next
        used = True
        _init_piece(rows, st)
        st[LINES] = 0
    elif cmd == CMD_MOVE:
        if fits(rows, st[CUR], st[ROT], st[X] + a, st[Y]):
            st[X] += a
    elif cmd == CMD_ROTATE:
        if st[CUR] != SQUARE:
            step = 3 if a == 1 else 1      # "rotate 1" calls rotateLeft()
            for _ in range(b):
                r = (st[ROT] + step) % 4
                if fits(rows, st[CUR], r, st[X], st[Y]):
                    st[ROT] = r
    elif cmd == CMD_DROP:
        st[Y] = drop_y(rows, st[CUR], st[ROT], st[X], st[Y])
        _piece_dropped(rows, st)
    elif cmd == CMD_NEW_PIECE:
        if 1 <= a <= NUM_SHAPES:
            st[Y] = drop_y(rows, st[CUR], st[ROT], st[X], st[Y])
            _piece_dropped(rows, st)
            st[CUR] = a
            _init_piece(rows, st)
            st[FINISHED] = 0

    # TetrisGame.update()
    if st[FINISHED]:
        st[FINISHED] = 0
        st[CUR] = st[NEXT]
        st[NEXT] = new_next
        used = True
        _init_piece(rows, st)
    else:
        if fits(rows, st[CUR], st[ROT], st[X], st[Y] - 1):
            st[Y] -= 1
        else:
            _piece_dropped(rows, st)
    return used


@njit(cache=True)
def stack_height(rows):
    """TetrisGame.getAllBricksHeight: non-empty rows counted from the bottom."""
    h = 0
    for y in range(H):
        if rows[y] == 0:
            break
        h += 1
    return h


@njit(cache=True)
def count_holes(rows):
    """TetrisGame.getAllBricksHoles: empty cells below a column's top block."""
    holes = 0
    for x in range(W):
        found = False
        for y in range(H - 1, -1, -1):
            if (rows[y] >> x) & 1:
                found = True
            elif found:
                holes += 1
    return holes


def occupancy(rows, st):
    """What the server draws: H x W bool array, row 0 = top of the screen."""
    grid = np.zeros((H, W), bool)
    for y in range(H):
        for x in range(W):
            grid[H - 1 - y, x] = (int(rows[y]) >> x) & 1
    p = int(st[CUR])
    if p != 0:
        for i in range(NBLOCKS[p]):
            cx = int(st[X]) + int(PX[p, st[ROT], i])
            cy = int(st[Y]) - int(PY[p, st[ROT], i])
            grid[H - 1 - cy, cx] = True
    return grid


class Game:
    """Convenience wrapper around `command` for tests and the Java adapter."""

    def __init__(self):
        self.rows = np.zeros(H, np.uint16)
        self.st = np.zeros(ST_SIZE, np.int32)

    def start(self, first_piece, next_piece):
        self.st[NEXT] = first_piece
        command(self.rows, self.st, CMD_START, 0, 0, next_piece)

    def send(self, cmd, a=0, b=1, new_next=0):
        return command(self.rows, self.st, cmd, a, b, new_next)

    @property
    def game_over(self):
        return bool(self.st[OVER])

    @property
    def lines(self):
        return int(self.st[LINES])

    @property
    def reported_next(self):
        """getNextPieceId(): 0 when the game is not running."""
        return int(self.st[NEXT]) if self.st[STARTED] else 0
