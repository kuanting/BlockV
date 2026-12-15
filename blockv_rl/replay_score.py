"""Score a Block V replay submission without running the agent.

This file is self-contained on purpose (standard library and pandas only): a copy of it is the metric of the Kaggle competition, see
kaggle/README.md. It is a second, plain-Python port of the game, checked
against blockv_rl/engine.py command by command in tests/test_replay.py.

A submission has one row per game:

    game_id, student_id, commands

`commands` is the list of requests the agent sent, separated by spaces:

    m3      move 3        (shift the piece by +3 columns; m-2 shifts left)
    r0      rotate 0      (rotate right once)
    r1x2    rotate 1 2    (rotate left twice)
    d       drop

The pieces of game g are fixed by the student id: seed = student_seed(id) + g.
The scorer replays the commands on those pieces and counts the lines.
"""

import hashlib
import re

import pandas as pd

W, H = 10, 20
FULL_ROW = (1 << W) - 1
SPAWN_X = W // 2 + 1
NUM_SHAPES = 10
SQUARE = 5
GAMES = 100
MAX_COMMANDS = 10_000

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
]


def _rotations(p, cells):
    out, cur = [], list(cells)
    for _ in range(4):
        out.append(tuple(cur))
        if p != SQUARE:                      # rotateRight: (x, y) -> (-y, x)
            cur = [(-y, x) for (x, y) in cur]
    return out


CELLS = [_rotations(p, c) for p, c in enumerate(_COORDS)]   # [piece][rotation]
SPAWN_Y = [H - 1 + min(y for _, y in c) for c in _COORDS]

_M64 = (1 << 64) - 1
_GOLDEN, _MIX1, _MIX2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB


def piece_stream(seed):
    """The pieces of the game with this seed (same as blockv_rl's BatchEnv)."""
    state = (seed * _MIX1 + _GOLDEN) & _M64
    while True:
        state = (state + _GOLDEN) & _M64
        z = state
        z = ((z ^ (z >> 30)) * _MIX1) & _M64
        z = ((z ^ (z >> 27)) * _MIX2) & _M64
        z ^= z >> 31
        yield 1 + (z >> 33) % NUM_SHAPES


def norm_id(student_id):
    """Student ids are compared in this form: upper case, no spaces, and an
    all-digit id without leading zeros (a CSV reader may turn 00123 into 123)."""
    s = str(student_id).strip().upper()
    return str(int(s)) if s.isdigit() else s


def student_seed(student_id, course_code):
    """First game seed of a student. Game g uses student_seed + g."""
    text = f"{course_code}:{norm_id(student_id)}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


class Game:
    """One game driven by server commands, with its pieces taken from a seed.

    Same rules as blockv_rl/engine.py `command`, which mirrors the Java server.
    """

    def __init__(self, seed):
        self.pieces = piece_stream(seed)
        self.rows = [0] * H
        self.rot, self.x, self.lines = 0, SPAWN_X, 0
        self.finished = self.over = False
        self.cur = next(self.pieces)
        self.nxt = next(self.pieces)
        self._init_piece()
        self._update()                       # the "start" request's gravity

    def fits(self, p, r, x, y):
        rows = self.rows
        for px, py in CELLS[p][r]:
            cx, cy = x + px, y - py
            if cx < 0 or cx >= W or cy < 0 or cy >= H or (rows[cy] >> cx) & 1:
                return False
        return True

    def _init_piece(self):
        self.rot, self.x, self.y = 0, SPAWN_X, SPAWN_Y[self.cur]
        if not self.fits(self.cur, 0, self.x, self.y):
            self.cur, self.over = 0, True

    def _piece_dropped(self):
        rows = self.rows
        for px, py in CELLS[self.cur][self.rot]:
            cx, cy = self.x + px, self.y - py
            if self.cur == 0:
                rows[cy] &= ~(1 << cx)
            else:
                rows[cy] |= 1 << cx
        n = 0
        for i in range(H - 1, -1, -1):       # the top row is never emptied
            if rows[i] == FULL_ROW:
                n += 1
                for k in range(i, H - 1):
                    rows[k] = rows[k + 1]
        if n:
            self.lines += n
            self.cur = self.rot = 0
        self.finished = True

    def _drop_y(self):
        y = self.y
        while y > 0 and self.fits(self.cur, self.rot, self.x, y - 1):
            y -= 1
        return y

    def _update(self):
        if self.finished:
            self.finished = False
            self.cur, self.nxt = self.nxt, next(self.pieces)
            self._init_piece()
        elif self.fits(self.cur, self.rot, self.x, self.y - 1):
            self.y -= 1
        else:
            self._piece_dropped()

    def move(self, dx):
        if self.fits(self.cur, self.rot, self.x + dx, self.y):
            self.x += dx
        self._update()

    def rotate(self, direction, times):
        if self.cur != SQUARE:
            step = 3 if direction == 1 else 1
            for _ in range(times):
                r = (self.rot + step) % 4
                if self.fits(self.cur, r, self.x, self.y):
                    self.rot = r
        self._update()

    def drop(self):
        self.y = self._drop_y()
        self._piece_dropped()
        self._update()


_TOKEN = re.compile(r"^(?:(d)|m(-?\d{1,2})|r([01])(?:x([1-4]))?)$")


def replay_game(seed, commands, max_commands=MAX_COMMANDS):
    """Lines cleared when `commands` (text) are replayed on the game `seed`.

    Stops at game over, at the first token that is not a command, or after
    max_commands commands, and returns the lines cleared up to there.
    """
    game = Game(seed)
    if not isinstance(commands, str):
        return 0
    for n, tok in enumerate(commands.split()):
        if game.over or n >= max_commands:
            break
        m = _TOKEN.match(tok)
        if m is None:
            break
        if m.group(1):
            game.drop()
        elif m.group(2) is not None:
            game.move(int(m.group(2)))
        else:
            game.rotate(int(m.group(3)), int(m.group(4) or 1))
    return game.lines


class ParticipantVisibleError(Exception):
    """Kaggle shows the message of this error to the participant."""


def score(solution: pd.DataFrame, submission: pd.DataFrame,
          row_id_column_name: str) -> float:
    """Kaggle metric: mean lines per game (higher is better).

    solution:   game_id, course_code, roster (valid student ids joined by
                ';', the same on every row; '*' accepts any id),
                max_commands
    submission: game_id, student_id, commands
    """
    for col in (row_id_column_name, "student_id", "commands"):
        if col not in submission.columns:
            raise ParticipantVisibleError(f"submission has no column '{col}'")
    ids = {norm_id(s) for s in submission["student_id"]}
    if len(ids) != 1:
        raise ParticipantVisibleError(
            "every row must carry the same student_id (your own)")
    student = ids.pop()
    raw = solution["roster"].iloc[0]         # "*" (or empty) = any id accepted
    roster = set() if pd.isna(raw) or str(raw).strip() == "*" else {
        norm_id(s) for s in str(raw).split(";") if s.strip()}
    if roster and student not in roster:
        raise ParticipantVisibleError(
            f"student_id '{student}' is not on the class list")
    base = student_seed(student, str(solution["course_code"].iloc[0]))
    played = {}
    for gid, text in zip(submission[row_id_column_name], submission["commands"]):
        if gid in played:
            raise ParticipantVisibleError(f"game_id {gid} appears twice")
        played[gid] = text
    total = 0
    for gid, cap in zip(solution[row_id_column_name], solution["max_commands"]):
        total += replay_game(base + int(gid), played.get(gid), int(cap))
    return total / len(solution)
