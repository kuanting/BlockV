"""Play on the real Java server and check the simulator against it.

    python -m blockv_rl.play_java linear runs/cem_2ply/best.npy --lookahead 6
    python -m blockv_rl.play_java net runs/search/best.pt --search-width 4

Several games run at once, one connection each. Every response from the
server is compared with a simulator that is sent the same commands, so a
finished run also proves the agent's commands did what it planned.
"""

import argparse
import json
import time

import numpy as np

from . import engine as E
from . import placements as P
from .features import NUM_FEATURES
from .java_env import JavaClient, format_command, port_open, start_server
from .linear import REQUEST_BUDGET, choose_linear


class LinearPolicy:
    def __init__(self, w, lookahead):
        self.w, self.lookahead = np.asarray(w, np.float64), lookahead
        self.ws1, self.ws2 = P.Workspace(), P.Workspace()
        self.f = np.zeros(NUM_FEATURES)

    def commands(self, games, idx):
        out = []
        for i in idx:
            st = games[i].st
            k, _ = choose_linear(
                games[i].rows, int(st[E.CUR]), int(st[E.NEXT]), int(st[E.Y]),
                self.w, self.lookahead, P.MAX_CMDS, self.ws1.rows, self.ws1.info,
                self.ws1.parent, self.ws2.rows, self.ws2.info, self.ws2.parent,
                self.f)
            out.append(self.ws1.commands(k))
        return out


class NetPolicy:
    def __init__(self, agent, n):
        from .batch import BatchEnv
        self.agent = agent
        self.env = BatchEnv(n, auto_reset=False)
        self.ws = P.Workspace()

    def commands(self, games, idx):
        env = self.env
        env.active[:] = False
        for i in idx:
            st = games[i].st
            env.boards[i] = games[i].rows
            env.cur[i], env.nxt[i], env.y0[i] = st[E.CUR], st[E.NEXT], st[E.Y]
            env.active[i] = True
        env.enumerate()
        choice, _ = self.agent.act(env)
        out = []
        for i in idx:
            # Same search as env.enumerate(), repeated to get the command path.
            n = self.ws.enumerate(games[i].rows, int(env.cur[i]), int(env.y0[i]))
            assert n >= env.count[i] and np.array_equal(
                self.ws.rows[choice[i]], env.cand_rows[i, choice[i]])
            out.append(self.ws.commands(int(choice[i])))
        return out


def verify(game, resp, what):
    ok = (resp.game_over == game.game_over and resp.lines == game.lines
          and resp.height == E.stack_height(game.rows)
          and resp.holes == E.count_holes(game.rows)
          and resp.next_id == game.reported_next
          and np.array_equal(resp.piece_grid() != 0,
                             E.occupancy(game.rows, game.st)))
    if not ok:
        raise AssertionError(f"simulator and server disagree after {what}")


def play(policy, n_games, parallel, max_pieces, log_every=0):
    """Returns per-game lines, pieces, requests, lines within REQUEST_BUDGET."""
    clients = [JavaClient() for _ in range(parallel)]
    games = [E.Game() for _ in range(parallel)]
    queue = [[] for _ in range(parallel)]
    stat = [None] * parallel            # [pieces, requests, early lines]
    results, started = [], 0
    running = [False] * parallel
    t0 = time.time()

    def start(i):
        resp = clients[i].send(E.CMD_START)
        ids = np.unique(resp.piece_grid())
        games[i].start(int(ids[ids != 0][0]), resp.next_id)
        verify(games[i], resp, "start")
        queue[i], stat[i], running[i] = [], [0, 0, 0], True

    while len(results) < n_games:
        for i in range(parallel):
            if not running[i] and started < n_games:
                start(i)
                started += 1
        need = [i for i in range(parallel) if running[i] and not queue[i]]
        for i, cmds in zip(need, policy.commands(games, need)):
            queue[i] = list(cmds)
            stat[i][0] += 1
        # One request per game per round: send them all, then read them all,
        # so the server works on the games side by side.
        live = [i for i in range(parallel) if running[i]]
        sent = {}
        for i in live:
            sent[i] = queue[i].pop(0)
            clients[i].sock.sendall(format_command(*sent[i]).encode() + b"\n")
        for i in live:
            resp = clients[i].read_response()
            games[i].send(*sent[i], new_next=resp.next_id)
            verify(games[i], resp, sent[i])
            stat[i][1] += 1
            if stat[i][1] <= REQUEST_BUDGET:
                stat[i][2] = games[i].lines
            done = games[i].game_over or (not queue[i] and stat[i][0] >= max_pieces)
            if done:
                running[i] = False
                results.append((games[i].lines, stat[i][0], stat[i][1], stat[i][2]))
                if log_every and len(results) % log_every == 0:
                    print(f"  {len(results)} games done, mean lines "
                          f"{np.mean([r[0] for r in results]):.1f}, "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    for c in clients:
        c.close()
    return np.array(results[:n_games])


def play_on_server(agent, games=16, parallel=8, max_pieces=500):
    """Play `agent` (anything with act(env) -> (choice, _)) on the Java server,
    starting the server if needed. Every response is checked against the
    simulator. Returns a small summary dict."""
    proc = None if port_open() else start_server()
    try:
        r = play(NetPolicy(agent, parallel), games, parallel, max_pieces)
    finally:
        if proc:
            proc.kill()
            proc.wait()          # so the port is free before anyone restarts it
    return {"games": len(r), "mean_lines": float(r[:, 0].mean()),
            "median_lines": float(np.median(r[:, 0])),
            "min_lines": int(r[:, 0].min()), "max_lines": int(r[:, 0].max()),
            "mean_pieces": float(r[:, 1].mean()),
            f"lines_in_{REQUEST_BUDGET}_requests": float(r[:, 3].mean()),
            "requests_checked": int(r[:, 2].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["linear", "net"])
    ap.add_argument("path")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--max-pieces", type=int, default=200_000)
    ap.add_argument("--lookahead", type=int, default=0)
    ap.add_argument("--search-width", type=int, default=0)
    ap.add_argument("--json")
    args = ap.parse_args()

    proc = None if port_open() else start_server()
    try:
        parallel = min(args.parallel, args.games)
        if args.kind == "linear":
            policy = LinearPolicy(np.load(args.path), args.lookahead)
        else:
            from . import model as M
            from .agent import ValueAgent
            net, ck = M.load(args.path)
            net.eval()
            policy = NetPolicy(ValueAgent(net, ck.get("gamma", 0.99),
                                          args.search_width,
                                          rho=ck.get("rho", 0.0)), parallel)
        t0 = time.time()
        r = play(policy, args.games, parallel, args.max_pieces,
                 log_every=max(1, args.games // 10))
    finally:
        if proc:
            proc.kill()
            proc.wait()          # so the port is free before anyone restarts it
    res = {"games": len(r), "mean_lines": float(r[:, 0].mean()),
           "median_lines": float(np.median(r[:, 0])),
           "min_lines": int(r[:, 0].min()), "max_lines": int(r[:, 0].max()),
           "mean_pieces": float(r[:, 1].mean()),
           "requests_per_piece": float(r[:, 2].sum() / r[:, 1].sum()),
           f"lines_in_{REQUEST_BUDGET}_requests": float(r[:, 3].mean()),
           "total_requests_checked": int(r[:, 2].sum()),
           "seconds": round(time.time() - t0, 1), "agent": args.kind,
           "path": args.path, "lookahead": args.lookahead,
           "search_width": args.search_width}
    for k, v in res.items():
        print(f"{k:28s} {v}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
