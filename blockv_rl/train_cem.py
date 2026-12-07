"""Stage 1: evolve the weights of the linear heuristic.

Noisy cross-entropy method (Szita & Lorincz 2006). Every candidate in a
generation plays the same piece sequences, so candidates are compared on
equal terms; the sequences change every generation.

    python -m blockv_rl.train_cem --out runs/cem_1ply
    python -m blockv_rl.train_cem --lookahead 6 --init runs/cem_1ply/best.npy \
        --sigma 3 --out runs/cem_2ply
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .engine import NUM_SHAPES
from .features import BCTS_START, FEATURE_NAMES, NUM_FEATURES
from .linear import play_linear_batch
from .placements import MAX_CMDS

EVAL_SEED_BASE = 10**6       # held-out seeds, shared with evaluate.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/cem")
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--population", type=int, default=96)
    ap.add_argument("--elite", type=int, default=10)
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--lookahead", type=int, default=0)
    ap.add_argument("--max-pieces", type=int, default=50000)
    ap.add_argument("--sigma", type=float, default=8.0)
    ap.add_argument("--noise", type=float, default=4.0,
                    help="extra variance, decays linearly to 0 over the run")
    ap.add_argument("--init", help=".npy weights to start from")
    ap.add_argument("--eval-games", type=int, default=96)
    ap.add_argument("--num-shapes", type=int, default=NUM_SHAPES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    mean = np.load(args.init) if args.init else BCTS_START.copy()
    std = np.full(NUM_FEATURES, args.sigma)
    eval_seeds = EVAL_SEED_BASE + np.arange(args.eval_games)
    best_eval, t0 = -1.0, time.time()
    log = open(out / "log.jsonl", "a")

    def held_out(w):
        lines, _, _ = play_linear_batch(w[None], eval_seeds, 10**9,
                                     args.lookahead, MAX_CMDS, args.num_shapes)
        return float(lines.mean()), float(np.median(lines))

    for gen in range(args.generations):
        pop = mean + std * rng.standard_normal((args.population, NUM_FEATURES))
        pop[0] = mean
        seeds = rng.integers(0, 2**31, args.games)
        lines, _, _ = play_linear_batch(pop, seeds, args.max_pieces,
                                     args.lookahead, MAX_CMDS, args.num_shapes)
        fitness = lines.mean(1)
        elite = pop[np.argsort(-fitness)[:args.elite]]
        mean = elite.mean(0)
        extra = args.noise * max(0.0, 1 - gen / (0.7 * args.generations))
        std = np.sqrt(elite.var(0) + extra)

        ev_mean, ev_median = held_out(mean)
        if ev_mean > best_eval:
            best_eval = ev_mean
            np.save(out / "best.npy", mean)
        np.save(out / "last.npy", mean)
        rec = dict(gen=gen, pop_mean=float(fitness.mean()),
                   pop_best=float(fitness.max()), eval_mean=ev_mean,
                   eval_median=ev_median, std=float(std.mean()),
                   minutes=(time.time() - t0) / 60, weights=mean.tolist())
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"gen {gen:3d}  population mean {fitness.mean():8.1f}  "
              f"best {fitness.max():8.1f}  held-out mean {ev_mean:8.1f} "
              f"median {ev_median:8.1f}  std {std.mean():.2f}  "
              f"{rec['minutes']:.1f} min", flush=True)

    print("best held-out mean lines:", best_eval)
    for name, v in zip(FEATURE_NAMES, np.load(out / "best.npy")):
        print(f"  {name:20s} {v:8.2f}")


if __name__ == "__main__":
    main()
