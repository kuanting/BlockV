"""Many games stepped together, for neural-network training and evaluation."""

import numpy as np
from numba import njit, prange

from .engine import FULL_ROW, H, NUM_SHAPES, SPAWN_Y, W
from .features import NUM_FEATURES, placement_features
from .linear import _GOLDEN, _MIX1, REQUEST_BUDGET, rand_piece
from .placements import (I_KIND, I_LEVEL, I_LINES, INFO_SIZE, MAX_CMDS,
                         can_spawn, enumerate_placements)

K = 40      # placements kept per decision (34 is the most on an open board)


@njit(parallel=True, cache=True)
def enumerate_batch(boards, cur, y0, active, max_cmds, num_shapes,
                    out_rows, out_info, out_dead, out_count):
    """Placements for every active game.

    out_dead[i, k] has bit p set if piece p could not spawn on the board
    after placement k, i.e. the game would end there if p came next.
    """
    for i in prange(boards.shape[0]):
        if not active[i]:
            out_count[i] = 0
            continue
        parent = np.zeros((max_cmds + 1, 4, W, 5), np.int32)
        n = enumerate_placements(boards[i], cur[i], y0[i], max_cmds,
                                 out_rows[i], out_info[i], parent)
        out_count[i] = n
        for k in range(n):
            d = 0
            for p in range(1, num_shapes + 1):
                if not can_spawn(out_rows[i, k], p):
                    d |= 1 << p
            out_dead[i, k] = d


@njit(parallel=True, cache=True)
def linear_scores(boards, cur, out_rows, out_info, out_count, w, scores):
    """w . features for every placement (the Stage 1 heuristic as a teacher)."""
    for i in prange(boards.shape[0]):
        f = np.zeros(NUM_FEATURES)
        for k in range(out_count[i]):
            placement_features(boards[i], cur[i], out_info[i, k],
                               out_rows[i, k], f)
            scores[i, k] = np.dot(w, f)


@njit(parallel=True, cache=True)
def batch_features(boards, cur, out_rows, out_info, out_count, feats):
    """Fill feats [N, K, NUM_FEATURES] with the features of every placement
    (zeros where a game has fewer than K placements)."""
    for i in prange(boards.shape[0]):
        f = np.zeros(NUM_FEATURES)
        for k in range(feats.shape[1]):
            if k < out_count[i]:
                placement_features(boards[i], cur[i], out_info[i, k],
                                   out_rows[i, k], f)
                feats[i, k, :] = f
            else:
                feats[i, k, :] = 0.0


@njit(cache=True)
def _reset(i, boards, cur, nxt, y0, rng, ep_lines, ep_pieces, ep_requests,
           ep_early, num_shapes, garbage_prob):
    boards[i, :] = 0
    # Some games start on a messy board, so that dangerous positions stay
    # in the training data when the agent has become good at avoiding them.
    if garbage_prob > 0 and (rand_piece(rng, i, 1000) - 1) < garbage_prob * 1000:
        n_rows = rand_piece(rng, i, 13)
        for y in range(n_rows):
            row = FULL_ROW
            for _ in range(rand_piece(rng, i, 4)):
                row &= ~(1 << (rand_piece(rng, i, W) - 1))
            boards[i, y] = row
    cur[i] = rand_piece(rng, i, num_shapes)
    nxt[i] = rand_piece(rng, i, num_shapes)
    y0[i] = SPAWN_Y[cur[i]] - 1      # the first piece has fallen one row
    ep_lines[i] = 0
    ep_pieces[i] = 0
    ep_requests[i] = 0
    ep_early[i] = 0


@njit(cache=True)
def advance_batch(boards, cur, nxt, y0, rng, ep_lines, ep_pieces, ep_requests,
                  ep_early, active, choice, cand_rows, cand_info, num_shapes,
                  max_pieces, auto_reset, garbage_prob, fin_lines, fin_pieces,
                  fin_early):
    """Apply the chosen placement in every active game and deal a piece.

    A finished game writes its totals to fin_lines / fin_pieces / fin_early
    (-1 otherwise) and is reset or made inactive. fin_early is the lines
    cleared within the first REQUEST_BUDGET server requests.
    """
    for i in range(boards.shape[0]):
        fin_lines[i] = -1
        fin_pieces[i] = -1
        fin_early[i] = -1
        if not active[i]:
            continue
        k = choice[i]
        boards[i, :] = cand_rows[i, k]
        ep_lines[i] += cand_info[i, k, I_LINES]
        ep_pieces[i] += 1
        ep_requests[i] += (cand_info[i, k, I_LEVEL] + 1
                           + cand_info[i, k, I_KIND])
        if ep_requests[i] <= REQUEST_BUDGET:
            ep_early[i] = ep_lines[i]
        cur[i] = nxt[i]
        nxt[i] = rand_piece(rng, i, num_shapes)
        y0[i] = SPAWN_Y[cur[i]]
        if not can_spawn(boards[i], cur[i]) or ep_pieces[i] >= max_pieces:
            fin_lines[i] = ep_lines[i]
            fin_pieces[i] = ep_pieces[i]
            fin_early[i] = ep_early[i]
            if auto_reset:
                _reset(i, boards, cur, nxt, y0, rng, ep_lines, ep_pieces,
                       ep_requests, ep_early, num_shapes, garbage_prob)
            else:
                active[i] = False


class BatchEnv:
    """N games. With `seeds`, game i deals the same pieces as
    linear.play_linear(seed=seeds[i]), so agents can be compared on
    identical piece sequences."""

    def __init__(self, n, seeds=None, max_cmds=MAX_CMDS, num_shapes=NUM_SHAPES,
                 max_pieces=10**9, auto_reset=True, garbage_prob=0.0, seed=0):
        self.n, self.max_cmds, self.num_shapes = n, max_cmds, num_shapes
        self.max_pieces, self.auto_reset = max_pieces, auto_reset
        self.garbage_prob = garbage_prob
        self.boards = np.zeros((n, H), np.uint16)
        self.cur = np.zeros(n, np.int32)
        self.nxt = np.zeros(n, np.int32)
        self.y0 = np.zeros(n, np.int32)
        self.ep_lines = np.zeros(n, np.int64)
        self.ep_pieces = np.zeros(n, np.int64)
        self.ep_requests = np.zeros(n, np.int64)
        self.ep_early = np.zeros(n, np.int64)
        self.active = np.ones(n, np.bool_)
        if seeds is None:
            seeds = np.random.default_rng(seed).integers(0, 2**62, n)
        with np.errstate(over="ignore"):
            self.rng = np.asarray(seeds).astype(np.uint64) * _MIX1 + _GOLDEN
        for i in range(n):
            # No garbage on the very first reset when seeds are fixed: it
            # would consume random numbers and change the piece sequence.
            _reset(i, self.boards, self.cur, self.nxt, self.y0, self.rng,
                   self.ep_lines, self.ep_pieces, self.ep_requests,
                   self.ep_early, num_shapes, 0.0)
        self.cand_rows = np.zeros((n, K, H), np.uint16)
        self.cand_info = np.zeros((n, K, INFO_SIZE), np.int32)
        self.cand_dead = np.zeros((n, K), np.int32)
        self.count = np.zeros(n, np.int32)
        self.fin_lines = np.zeros(n, np.int64)
        self.fin_pieces = np.zeros(n, np.int64)
        self.fin_early = np.zeros(n, np.int64)

    def enumerate(self):
        enumerate_batch(self.boards, self.cur, self.y0, self.active,
                        self.max_cmds, self.num_shapes, self.cand_rows,
                        self.cand_info, self.cand_dead, self.count)

    def advance(self, choice):
        advance_batch(self.boards, self.cur, self.nxt, self.y0, self.rng,
                      self.ep_lines, self.ep_pieces, self.ep_requests,
                      self.ep_early, self.active,
                      np.asarray(choice, np.int64), self.cand_rows,
                      self.cand_info, self.num_shapes, self.max_pieces,
                      self.auto_reset, self.garbage_prob, self.fin_lines,
                      self.fin_pieces, self.fin_early)
        return self.fin_lines, self.fin_pieces, self.fin_early
