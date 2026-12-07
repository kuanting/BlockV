"""Score an agent on fixed piece sequences in the simulator.

    python -m blockv_rl.evaluate linear runs/cem_2ply/best.npy --lookahead 6
    python -m blockv_rl.evaluate net runs/value/best.pt
    python -m blockv_rl.evaluate net runs/search/best.pt --search-width 4

All agents see the same held-out seeds, so results are directly comparable.
"""

import argparse
import json
import time

import numpy as np

from .linear import REQUEST_BUDGET, evaluate_linear
from .train_cem import EVAL_SEED_BASE


def summarize(lines, pieces, early, capped):
    return dict(games=len(lines), mean_lines=float(lines.mean()),
                median_lines=float(np.median(lines)),
                p10_lines=float(np.percentile(lines, 10)),
                p90_lines=float(np.percentile(lines, 90)),
                min_lines=int(lines.min()), max_lines=int(lines.max()),
                mean_pieces=float(pieces.mean()),
                games_cut_off=int(capped.sum()),
                **{f"lines_in_{REQUEST_BUDGET}_requests": float(early.mean())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["linear", "net"])
    ap.add_argument("path")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--max-pieces", type=int, default=200_000,
                    help="games still running after this many pieces are cut off")
    ap.add_argument("--lookahead", type=int, default=0, help="linear agent")
    ap.add_argument("--search-width", type=int, default=0, help="net agent")
    ap.add_argument("--json", help="write the summary here")
    args = ap.parse_args()

    seeds = EVAL_SEED_BASE + np.arange(args.games)
    t0 = time.time()
    if args.kind == "linear":
        lines, pieces, early = evaluate_linear(
            np.load(args.path), seeds, args.max_pieces, args.lookahead)
    else:
        from . import model as M
        from .agent import ValueAgent, play_games
        net, ck = M.load(args.path)
        net.eval()
        agent = ValueAgent(net, ck.get("gamma", 0.99), args.search_width,
                           rho=ck.get("rho", 0.0))
        lines, pieces, early = play_games(agent, seeds, args.max_pieces,
                                          progress=5000)
    res = summarize(lines, pieces, early, pieces >= args.max_pieces)
    res.update(agent=args.kind, path=args.path, lookahead=args.lookahead,
               search_width=args.search_width,
               seconds=round(time.time() - t0, 1))
    for k, v in res.items():
        print(f"{k:28s} {v}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
