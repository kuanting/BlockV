"""Linear-heuristic player and a parallel game runner for it."""

import numpy as np
from numba import njit, prange

from .engine import H, NUM_SHAPES, SPAWN_Y, W
from .features import (F_ERODED, F_LINES, NUM_FEATURES, placement_features)
from .placements import (I_KIND, I_LEVEL, I_LINES, INFO_SIZE, MAX_CMDS,
                         MAX_PLACEMENTS, can_spawn, enumerate_placements)

REQUEST_BUDGET = 1000    # the old notebook scored agents over 1000 requests

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S33 = (np.uint64(30), np.uint64(27), np.uint64(31),
                          np.uint64(33))
DEAD = -1e18


@njit(cache=True)
def rand_piece(rng, i, num_shapes):
    """Uniform piece id in 1..num_shapes from the splitmix64 state rng[i]."""
    rng[i] += _GOLDEN
    z = rng[i]
    z = (z ^ (z >> _S30)) * _MIX1
    z = (z ^ (z >> _S27)) * _MIX2
    z = z ^ (z >> _S31)
    return 1 + int((z >> _S33) % np.uint64(num_shapes))


@njit(cache=True)
def choose_linear(rows, cur, nxt, y0, w, lookahead, max_cmds,
                  rows1, info1, parent1, rows2, info2, parent2, f):
    """Index of the best placement in rows1/info1, which this call fills.

    lookahead = 0: score each placement by w . features.
    lookahead > 0: for the `lookahead` best of those, also place the known
    next piece in the best way and score the board after both.
    Returns (index, number of placements).
    """
    n = enumerate_placements(rows, cur, y0, max_cmds, rows1, info1, parent1)
    score = np.empty(n)
    gain = np.empty(n)
    for k in range(n):
        if not can_spawn(rows1[k], nxt):
            score[k] = DEAD
            continue
        placement_features(rows, cur, info1[k], rows1[k], f)
        score[k] = np.dot(w, f)
        gain[k] = w[F_LINES] * f[F_LINES] + w[F_ERODED] * f[F_ERODED]
    if lookahead > 0:
        order = np.argsort(-score)
        for t in range(n):
            k = order[t]
            if score[k] == DEAD:
                continue
            if t >= lookahead:
                score[k] = DEAD / 2     # not examined: below every examined one
                continue
            n2 = enumerate_placements(rows1[k], nxt, SPAWN_Y[nxt], max_cmds,
                                      rows2, info2, parent2)
            best = DEAD / 4
            for j in range(n2):
                placement_features(rows1[k], nxt, info2[j], rows2[j], f)
                v = np.dot(w, f)
                if v > best:
                    best = v
            score[k] = gain[k] + best
    return int(np.argmax(score)), n


@njit(cache=True)
def play_linear(w, seed, max_pieces, lookahead, max_cmds, num_shapes):
    """One game with the linear player.

    Returns (lines, pieces placed, lines within the first REQUEST_BUDGET
    server requests).
    """
    rows = np.zeros(H, np.uint16)
    rows1 = np.zeros((MAX_PLACEMENTS, H), np.uint16)
    info1 = np.zeros((MAX_PLACEMENTS, INFO_SIZE), np.int32)
    parent1 = np.zeros((max_cmds + 1, 4, W, 5), np.int32)
    rows2 = np.zeros((MAX_PLACEMENTS, H), np.uint16)
    info2 = np.zeros((MAX_PLACEMENTS, INFO_SIZE), np.int32)
    parent2 = np.zeros((max_cmds + 1, 4, W, 5), np.int32)
    f = np.zeros(NUM_FEATURES)
    rng = np.zeros(1, np.uint64)
    rng[0] = np.uint64(seed) * _MIX1 + _GOLDEN
    cur = rand_piece(rng, 0, num_shapes)
    nxt = rand_piece(rng, 0, num_shapes)
    y0 = SPAWN_Y[cur] - 1          # the first piece has fallen one row
    lines = 0
    pieces = 0
    requests = 0
    early_lines = 0
    while pieces < max_pieces:
        k, n = choose_linear(rows, cur, nxt, y0, w, lookahead, max_cmds,
                             rows1, info1, parent1, rows2, info2, parent2, f)
        rows[:] = rows1[k]
        lines += info1[k, I_LINES]
        pieces += 1
        requests += info1[k, I_LEVEL] + 1 + info1[k, I_KIND]
        if requests <= REQUEST_BUDGET:
            early_lines = lines
        cur = nxt
        nxt = rand_piece(rng, 0, num_shapes)
        if not can_spawn(rows, cur):
            break
        y0 = SPAWN_Y[cur]
    return lines, pieces, early_lines


@njit(parallel=True, cache=True)
def play_linear_batch(weights, seeds, max_pieces, lookahead, max_cmds,
                      num_shapes):
    """Every weight vector plays every seed.

    Returns lines, pieces, lines within REQUEST_BUDGET requests; each [C, G].
    """
    c, g = weights.shape[0], seeds.shape[0]
    lines = np.zeros((c, g), np.int64)
    pieces = np.zeros((c, g), np.int64)
    early = np.zeros((c, g), np.int64)
    for i in prange(c * g):
        a, b = i // g, i % g
        lines[a, b], pieces[a, b], early[a, b] = play_linear(
            weights[a], seeds[b], max_pieces, lookahead, max_cmds, num_shapes)
    return lines, pieces, early


def evaluate_linear(w, seeds, max_pieces=10**9, lookahead=0,
                    max_cmds=MAX_CMDS, num_shapes=NUM_SHAPES):
    lines, pieces, early = play_linear_batch(
        np.ascontiguousarray(w, np.float64)[None], np.asarray(seeds, np.int64),
        max_pieces, lookahead, max_cmds, num_shapes)
    return lines[0], pieces[0], early[0]
