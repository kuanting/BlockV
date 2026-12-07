"""Hand-made board features for the linear heuristic (Stage 1).

The set is the Dellacherie / BCTS family used for classic Tetris, plus
bumpiness and maximum height.
"""

import numpy as np
from numba import njit

from .engine import FULL_ROW, H, NBLOCKS, PX, PY, W
from .placements import I_LINES, I_ROT, I_X, I_Y

(F_LANDING, F_ERODED, F_ROW_TRANS, F_COL_TRANS, F_HOLES, F_WELLS,
 F_HOLE_DEPTH, F_ROWS_WITH_HOLES, F_BUMPINESS, F_MAX_HEIGHT,
 F_LINES) = range(11)
NUM_FEATURES = 11
FEATURE_NAMES = ["landing_height", "eroded_cells", "row_transitions",
                 "column_transitions", "holes", "cumulative_wells",
                 "hole_depth", "rows_with_holes", "bumpiness", "max_height",
                 "lines"]

# Published BCTS weights for classic Tetris (Thiery & Scherrer 2009), used
# only as the starting mean of the search. The last three start at 0.
BCTS_START = np.array([-12.63, 6.60, -9.22, -19.77, -13.08, -10.49, -1.61,
                       -24.04, 0.0, 0.0, 0.0])


@njit(cache=True)
def popcount(v):
    v = np.int64(v)
    c = 0
    while v:
        v &= v - 1
        c += 1
    return c


@njit(cache=True)
def placement_features(before, p, info, after, f):
    """Fill f with the features of placing piece p as described by `info`.

    `before` / `after` are the boards before the placement and after it
    (with lines cleared).
    """
    r, x, y, lines = info[I_ROT], info[I_X], info[I_Y], info[I_LINES]

    # Where the piece landed, and how many of its own cells were cleared.
    lo, hi = H, -1
    eroded = 0
    for i in range(NBLOCKS[p]):
        cy = y - PY[p, r, i]
        lo = min(lo, cy)
        hi = max(hi, cy)
        if lines > 0:
            row = np.int64(before[cy])
            for j in range(NBLOCKS[p]):
                if y - PY[p, r, j] == cy:
                    row |= 1 << (x + PX[p, r, j])
            if row == FULL_ROW:
                eroded += 1
    f[F_LANDING] = 0.5 * (lo + hi)
    f[F_ERODED] = lines * eroded
    f[F_LINES] = lines

    top = 0
    for yy in range(H):
        if after[yy]:
            top = yy + 1
    f[F_MAX_HEIGHT] = top

    row_trans = 0
    col_trans = popcount(~np.int64(after[0]) & FULL_ROW)      # against the floor
    holes = 0
    rows_with_holes = 0
    above = 0
    for yy in range(top - 1, -1, -1):
        row = np.int64(after[yy])
        row_trans += popcount((row ^ (row >> 1)) & (FULL_ROW >> 1))
        row_trans += (1 - (row & 1)) + (1 - ((row >> (W - 1)) & 1))
        if yy + 1 < H:
            col_trans += popcount(row ^ np.int64(after[yy + 1]))
        else:
            col_trans += popcount(row)
        h = above & ~row
        if h:
            holes += popcount(h)
            rows_with_holes += 1
        above |= row
    f[F_ROW_TRANS] = row_trans
    f[F_COL_TRANS] = col_trans
    f[F_HOLES] = holes
    f[F_ROWS_WITH_HOLES] = rows_with_holes

    wells = 0
    hole_depth = 0
    bumpiness = 0
    prev_height = 0
    for xx in range(W):
        height = 0
        filled_above = 0
        run = 0
        for yy in range(top - 1, -1, -1):
            row = np.int64(after[yy])
            if (row >> xx) & 1:
                if height == 0:
                    height = yy + 1
                filled_above += 1
                run = 0
            else:
                if filled_above:
                    hole_depth += filled_above
                left = xx == 0 or (row >> (xx - 1)) & 1
                right = xx == W - 1 or (row >> (xx + 1)) & 1
                if left and right:
                    run += 1
                    wells += run
                else:
                    run = 0
        if xx > 0:
            bumpiness += abs(height - prev_height)
        prev_height = height
    f[F_WELLS] = wells
    f[F_HOLE_DEPTH] = hole_depth
    f[F_BUMPINESS] = bumpiness
