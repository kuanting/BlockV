"""Acting with the value network: greedy one-step choice or expectimax search."""

import numpy as np
import torch

from .batch import K, BatchEnv, enumerate_batch
from .engine import H, SPAWN_Y
from .placements import I_LINES, INFO_SIZE

NEG = -1e9


def dead_bits(dead, num_shapes):
    """Bitmask [..] -> bool [.., num_shapes]; True = that piece ends the game."""
    ids = torch.arange(1, num_shapes + 1, device=dead.device)
    return ((dead.unsqueeze(-1) >> ids) & 1).bool()


class ValueAgent:
    """Chooses placements for a BatchEnv.

    search_width = 0: pick argmax of  lines + gamma * V(board after)[next].
    search_width = w: for the w best of those, also try every placement of
    the known next piece and average the value over the 10 pieces that could
    follow it (an exact expectation, since pieces are uniform).
    """

    def __init__(self, net, gamma, search_width=0, device="cuda",
                 max_batch=32768, rho=0.0):
        self.net, self.gamma, self.width = net, gamma, search_width
        # Rewards are lines - rho, and a lost game is worth `self.dead`
        # (see train_value.py).
        self.rho, self.dead = rho, -rho / (1 - gamma)
        self.device, self.max_batch = device, max_batch
        self.S = net.config["num_shapes"]
        self._scratch = None

    @torch.no_grad()
    def values(self, rows, count):
        """rows [N, K, H] numpy, count [N] -> V [N, K, S] (0 where unused)."""
        n = rows.shape[0]
        rows_t = torch.from_numpy(rows.view(np.int16)).to(self.device)
        count_t = torch.from_numpy(count).to(self.device)
        mask = torch.arange(K, device=self.device)[None] < count_t[:, None]
        flat = rows_t[mask]
        out = torch.zeros((n, K, self.S), device=self.device)
        if flat.shape[0]:
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=self.device == "cuda"):
                parts = [self.net(flat[i:i + self.max_batch])
                         for i in range(0, flat.shape[0], self.max_batch)]
            out[mask] = torch.cat(parts).float()
        return out, mask

    @torch.no_grad()
    def q_values(self, env):
        """One-step values of every placement, [N, K] (NEG where unused)."""
        v, mask = self.values(env.cand_rows, env.count)
        dev = self.device
        nxt = torch.from_numpy(env.nxt).to(dev).long() - 1
        lines = torch.from_numpy(env.cand_info[:, :, I_LINES]).to(dev).float()
        dead = dead_bits(torch.from_numpy(env.cand_dead).to(dev), self.S)
        idx = nxt[:, None, None].expand(-1, K, 1)
        v_next = v.gather(2, idx).squeeze(2)
        dead_next = dead.gather(2, idx).squeeze(2)
        q = lines - self.rho + self.gamma * torch.where(dead_next, self.dead, v_next)
        return torch.where(mask, q, NEG), lines, dead_next

    @torch.no_grad()
    def act(self, env):
        """Returns (choice [N] numpy, q [N, K] tensor). Call env.enumerate() first."""
        q, lines, dead_next = self.q_values(env)
        if self.width <= 0:
            return q.argmax(1).cpu().numpy(), q
        n, w = env.n, min(self.width, K)
        top_q, top = q.topk(w, dim=1)                        # [N, w]
        expand = (top_q > NEG / 2) & ~dead_next.gather(1, top)
        top_np = top.cpu().numpy()
        s = self._scratch
        if s is None or s["rows"].shape[0] != n * w:
            s = self._scratch = dict(
                rows=np.zeros((n * w, K, H), np.uint16),
                info=np.zeros((n * w, K, INFO_SIZE), np.int32),
                dead=np.zeros((n * w, K), np.int32),
                count=np.zeros(n * w, np.int32))
        boards = env.cand_rows[np.arange(n)[:, None], top_np].reshape(n * w, H)
        piece = np.repeat(env.nxt, w)
        y0 = SPAWN_Y[piece].astype(np.int32)
        active = (expand & torch.from_numpy(env.active).to(self.device)[:, None]
                  ).cpu().numpy().reshape(-1)
        enumerate_batch(boards, piece, y0, active, env.max_cmds, self.S,
                        s["rows"], s["info"], s["dead"], s["count"])
        v2, mask2 = self.values(s["rows"], s["count"])       # [N*w, K, S]
        dead2 = dead_bits(torch.from_numpy(s["dead"]).to(self.device), self.S)
        ev = torch.where(dead2, self.dead, v2).mean(2)       # average over pieces
        lines2 = torch.from_numpy(s["info"][:, :, I_LINES]).to(self.device).float()
        q_child = torch.where(mask2, lines2 - self.rho + self.gamma * ev, NEG)
        best = q_child.max(1).values.view(n, w)
        q2 = torch.where(best > NEG / 2,
                         lines.gather(1, top) - self.rho + self.gamma * best,
                         top_q)
        self.last_search = dict(boards=boards, piece=piece, active=active, **s)
        choice = top.gather(1, q2.argmax(1, keepdim=True)).squeeze(1)
        return choice.cpu().numpy(), q


def play_games(agent, seeds, max_pieces=10**9, num_shapes=None, progress=None):
    """Greedy games on fixed piece sequences.

    Returns (lines, pieces, lines within the first 1000 requests) per seed.
    """
    seeds = np.asarray(seeds)
    env = BatchEnv(len(seeds), seeds=seeds, num_shapes=num_shapes or agent.S,
                   max_pieces=max_pieces, auto_reset=False)
    lines = np.zeros(len(seeds), np.int64)
    pieces = np.zeros(len(seeds), np.int64)
    early = np.zeros(len(seeds), np.int64)
    step = 0
    while env.active.any():
        env.enumerate()
        choice, _ = agent.act(env)
        fl, fp, fe = env.advance(choice)
        done = fl >= 0
        lines[done], pieces[done], early[done] = fl[done], fp[done], fe[done]
        step += 1
        if progress and step % progress == 0:
            print(f"  step {step}: {int(env.active.sum())} games still running",
                  flush=True)
    return lines, pieces, early
