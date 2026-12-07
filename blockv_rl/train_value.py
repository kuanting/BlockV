"""Stages 2 and 3: learn the afterstate value network by self-play.

Each decision (board, piece to place) is stored with all its placements.
The training target for V(board)[piece] is

    mean over the 10 possible following pieces n of
        max over placements k of  lines_k + gamma * V_target(board_k)[n]

The max is over real placements and the mean over pieces is exact, so the
only sampling noise is in which states get visited.

Rewards are centred: each placement earns lines - rho, where rho = 0.43 is
the long-run lines per piece of any player that survives (4.3 cells per
piece, 10 cells per line). A lost game is worth -rho / (1 - gamma), the
value of earning nothing for ever. This is the usual discounted value shifted
by a constant, so the best policy is the same, but a safe board is worth
about 0 from the first step of training. Without it the values of all safe
boards have to climb to rho / (1 - gamma) one target update at a time.

Stage 2:  python -m blockv_rl.train_value --out runs/value
Stage 3:  python -m blockv_rl.train_value --out runs/search \
              --init runs/value/best.pt --search-width 4
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import model as M
from .agent import NEG, ValueAgent, dead_bits, play_games
from .batch import K, BatchEnv, linear_scores
from .engine import H
from .placements import I_LINES
from .train_cem import EVAL_SEED_BASE


class Replay:
    """Ring buffer of decisions, kept on the GPU."""

    def __init__(self, capacity, device):
        self.capacity, self.device = capacity, device
        self.board = torch.zeros((capacity, H), dtype=torch.int16, device=device)
        self.piece = torch.zeros(capacity, dtype=torch.int64, device=device)
        self.cand = torch.zeros((capacity, K, H), dtype=torch.int16, device=device)
        self.lines = torch.zeros((capacity, K), dtype=torch.int8, device=device)
        self.dead = torch.zeros((capacity, K), dtype=torch.int32, device=device)
        self.count = torch.zeros(capacity, dtype=torch.int16, device=device)
        self.size = self.pos = 0

    def add(self, board, piece, cand, lines, dead, count, keep):
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            return
        slot = torch.from_numpy((self.pos + np.arange(len(idx))) % self.capacity
                                ).to(self.device)

        def put(dst, src, dtype):
            dst[slot] = torch.from_numpy(
                np.ascontiguousarray(src[idx]).astype(dtype, copy=False)
            ).to(self.device)

        put(self.board, board.view(np.int16), np.int16)
        put(self.piece, piece, np.int64)
        put(self.cand, cand.view(np.int16), np.int16)
        put(self.lines, lines, np.int8)
        put(self.dead, dead, np.int32)
        put(self.count, count, np.int16)
        self.pos = (self.pos + len(idx)) % self.capacity
        self.size = min(self.capacity, self.size + len(idx))


def td_loss(net, target, buf, batch, gamma, rho, double=True):
    S = net.config["num_shapes"]
    idx = torch.randint(0, buf.size, (batch,), device=buf.device)
    cand = buf.cand[idx]
    mask = torch.arange(K, device=buf.device)[None] < buf.count[idx][:, None]
    with torch.no_grad():
        v = torch.zeros((batch, K, S), device=buf.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v[mask] = target(cand[mask]).float()
        dead = dead_bits(buf.dead[idx], S)
        q = (buf.lines[idx].float().unsqueeze(-1) - rho
             + gamma * torch.where(dead, -rho / (1 - gamma), v))
        q = torch.where(mask.unsqueeze(-1), q, NEG)
        if double:
            # Double Q-learning: the online net picks the placement, the
            # target net scores it. Taking the max of one noisy estimate is
            # biased upward, and bootstrapping multiplies that bias by
            # 1 / (1 - gamma).
            v2 = torch.zeros((batch, K, S), device=buf.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v2[mask] = net(cand[mask]).float()
            q2 = (buf.lines[idx].float().unsqueeze(-1) - rho
                  + gamma * torch.where(dead, -rho / (1 - gamma), v2))
            q2 = torch.where(mask.unsqueeze(-1), q2, NEG)
            y = q.gather(1, q2.argmax(1, keepdim=True)).squeeze(1).mean(1)
        else:
            y = q.max(1).values.mean(1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(buf.board[idx])
    pred = pred.gather(1, (buf.piece[idx] - 1).unsqueeze(1)).squeeze(1)
    loss = F.smooth_l1_loss(pred / M.VALUE_SCALE, y / M.VALUE_SCALE)
    return loss, pred.mean().item(), y.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/value")
    ap.add_argument("--init", help="checkpoint to continue from")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this long")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--rho", type=float, default=0.43,
                    help="reward offset per piece; 0 = plain discounted lines")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=None,
                    help="decay lr linearly to this by the end of the run")
    ap.add_argument("--no-double", action="store_true",
                    help="plain max targets instead of double Q-learning")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--updates", type=int, default=4, help="gradient steps per iteration")
    ap.add_argument("--replay", type=int, default=1_000_000)
    ap.add_argument("--warmup", type=int, default=20, help="iterations before training")
    ap.add_argument("--target-every", type=int, default=200, help="gradient steps")
    ap.add_argument("--eps-max", type=float, default=0.2)
    ap.add_argument("--garbage", type=float, default=0.2)
    ap.add_argument("--search-width", type=int, default=0)
    ap.add_argument("--tree-samples", type=float, default=0.25,
                    help="share of searched positions also stored for training")
    ap.add_argument("--teacher", help="linear weights (.npy) that steer some games early on")
    ap.add_argument("--teacher-iters", type=int, default=2000)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--eval-max-pieces", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cudnn.benchmark = True

    if args.init:
        net, _ = M.load(args.init, dev)
    else:
        net = M.ValueNet(args.channels, args.blocks).to(dev)
    net = net.to(memory_format=torch.channels_last)
    target = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    agent = ValueAgent(net, args.gamma, args.search_width, dev, rho=args.rho)
    # Held-out games are played without search: with search they last far
    # too long to run during training.
    eval_agent = ValueAgent(net, args.gamma, 0, dev, rho=args.rho)
    env = BatchEnv(args.envs, garbage_prob=args.garbage, seed=args.seed)
    buf = Replay(args.replay, dev)
    teacher = np.load(args.teacher) if args.teacher else None
    teacher_scores = np.zeros((args.envs, K))

    # Each game has its own exploration rate, from eps_max down to ~0, so
    # the data mixes careful play with mistakes and their consequences.
    eps = args.eps_max ** (1 + 7 * np.arange(args.envs) / max(1, args.envs - 1))
    eval_seeds = EVAL_SEED_BASE + np.arange(args.eval_games)
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    grad_steps, best = 0, -1.0
    recent, stats = [], dict(loss=0.0, pred=0.0, y=0.0, n=0)

    for it in range(1, args.iters + 1):
        env.enumerate()
        net.eval()
        choice, _ = agent.act(env)
        explore = rng.random(args.envs) < eps
        choice = np.where(explore, rng.integers(0, 10**6, args.envs) % env.count,
                          choice)
        if teacher is not None and it < args.teacher_iters:
            share = 0.5 * (1 - it / args.teacher_iters)
            led = np.arange(args.envs) % 100 < 100 * share
            linear_scores(env.boards, env.cur, env.cand_rows, env.cand_info,
                          env.count, teacher, teacher_scores)
            valid = np.arange(K)[None] < env.count[:, None]
            best_k = np.where(valid, teacher_scores, -np.inf).argmax(1)
            choice = np.where(led & ~explore, best_k, choice)

        buf.add(env.boards, env.cur, env.cand_rows, env.cand_info[:, :, I_LINES],
                env.cand_dead, env.count, env.active)
        if args.search_width > 0 and args.tree_samples > 0:
            s = agent.last_search
            keep = s["active"] & (rng.random(len(s["active"])) < args.tree_samples)
            buf.add(s["boards"], s["piece"], s["rows"], s["info"][:, :, I_LINES],
                    s["dead"], s["count"], keep)

        fin_lines, _, _ = env.advance(choice)
        # Training-game scores, from the careful half of the games only.
        recent.extend(fin_lines[(fin_lines >= 0) & (eps < 0.01)].tolist())

        if args.lr_final is not None:
            frac = max(it / args.iters, (time.time() - t0) / 60 / args.minutes
                       if args.minutes else 0.0)
            for g in opt.param_groups:
                g["lr"] = args.lr + (args.lr_final - args.lr) * min(1.0, frac)
        if it > args.warmup:
            net.train()
            for _ in range(args.updates):
                loss, pred, y = td_loss(net, target, buf, args.batch,
                                        args.gamma, args.rho,
                                        not args.no_double)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                grad_steps += 1
                stats["loss"] += loss.item()
                stats["pred"] += pred
                stats["y"] += y
                stats["n"] += 1
                if grad_steps % args.target_every == 0:
                    target.load_state_dict(net.state_dict())

        minutes = (time.time() - t0) / 60
        last = it == args.iters or (args.minutes and minutes > args.minutes)
        if it % 100 == 0 or last:
            n = max(1, stats["n"])
            rec = dict(iter=it, decisions=it * args.envs, minutes=minutes,
                       loss=stats["loss"] / n, pred=stats["pred"] / n,
                       target=stats["y"] / n, replay=buf.size,
                       train_lines=float(np.mean(recent[-500:])) if recent else 0.0)
            stats = dict(loss=0.0, pred=0.0, y=0.0, n=0)
            if it % args.eval_every == 0 or last:
                net.eval()
                lines, _, early = play_games(eval_agent, eval_seeds,
                                             args.eval_max_pieces)
                rec.update(eval_mean=float(lines.mean()),
                           eval_median=float(np.median(lines)),
                           eval_early=float(early.mean()),
                           minutes=(time.time() - t0) / 60)
                M.save(net, out / "last.pt", iter=it, eval_mean=rec["eval_mean"],
                       gamma=args.gamma, rho=args.rho)
                if rec["eval_mean"] > best:
                    best = rec["eval_mean"]
                    M.save(net, out / "best.pt", iter=it, eval_mean=best,
                           gamma=args.gamma, rho=args.rho)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                            for k, v in rec.items()), flush=True)
        if last:
            break
    print("best held-out mean lines:", best)


if __name__ == "__main__":
    main()
