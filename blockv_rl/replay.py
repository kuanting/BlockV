"""Record an agent's games as a replay file, and score replay files.

    from blockv_rl.replay import make_submission
    make_submission(agent, student_id="B12345678", course_code="BLOCKV-2026",
                    path="submission.csv")

    python -m blockv_rl.replay score submission.csv --course-code BLOCKV-2026

The file holds the commands the agent sent in 100 games whose pieces are
fixed by the student id. Scoring replays them (replay_score.py); the agent
itself is never run by the grader.
"""

import argparse
import csv
import sys

import numpy as np

from . import engine as E
from .replay_score import (GAMES, MAX_COMMANDS, ParticipantVisibleError,
                           piece_stream, replay_game, student_seed)


def token(cmd, a, b):
    if cmd == E.CMD_DROP:
        return "d"
    if cmd == E.CMD_MOVE:
        return f"m{a}"
    if cmd == E.CMD_ROTATE:
        return f"r{a}" if b == 1 else f"r{a}x{b}"
    raise ValueError(f"command {cmd} cannot be recorded")


def record_games(agent, seeds, max_commands=MAX_COMMANDS):
    """Play `agent` on the games `seeds` and record its commands.

    `agent` is anything with act(env) -> (choice, _), as in the tutorials.
    Returns (list of command strings, lines per game).
    """
    from .play_java import NetPolicy            # turns placements into commands

    n = len(seeds)
    policy = NetPolicy(agent, n)
    games = [E.Game() for _ in range(n)]
    streams = [piece_stream(int(s)) for s in seeds]
    pending = [0] * n
    for g, s in zip(games, streams):
        g.start(next(s), next(s))
    for i, s in enumerate(streams):
        pending[i] = next(s)
    queue = [[] for _ in range(n)]
    log = [[] for _ in range(n)]
    running = [not g.game_over for g in games]
    while any(running):
        need = [i for i in range(n) if running[i] and not queue[i]]
        for i, cmds in zip(need, policy.commands(games, need)):
            queue[i] = list(cmds)
        for i in range(n):
            if not running[i]:
                continue
            cmd = queue[i].pop(0)
            if games[i].send(*cmd, new_next=pending[i]):
                pending[i] = next(streams[i])
            log[i].append(token(*cmd))
            if games[i].game_over or len(log[i]) >= max_commands:
                running[i] = False
    return [" ".join(l) for l in log], np.array([g.lines for g in games])


def write_submission(path, student_id, commands):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "student_id", "commands"])
        for g, text in enumerate(commands):
            w.writerow([g, student_id, text])


def read_submission(path):
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def score_file(path, course_code, roster=None, max_commands=MAX_COMMANDS,
               games=GAMES):
    """Replay a submission file. Returns (student id, lines per game).

    Games missing from the file score 0. `roster` is an optional collection
    of valid student ids.
    """
    rows = read_submission(path)
    ids = {r["student_id"].strip().upper() for r in rows}
    if len(ids) != 1:
        raise ParticipantVisibleError("every row must carry the same student_id")
    student = ids.pop()
    if roster is not None and student not in {s.strip().upper() for s in roster}:
        raise ParticipantVisibleError(f"student_id '{student}' is not on the class list")
    base = student_seed(student, course_code)
    played = {}
    for r in rows:
        gid = int(r["game_id"])
        if gid in played:
            raise ParticipantVisibleError(f"game_id {gid} appears twice")
        played[gid] = r["commands"]
    lines = [replay_game(base + g, played.get(g), max_commands)
             for g in range(games)]
    return student, np.array(lines)


def make_submission(agent, student_id, course_code, path="submission.csv",
                    max_commands=MAX_COMMANDS, games=GAMES):
    """Play the student's games with `agent`, write the replay file, and
    return the score the grader will compute from it."""
    seeds = student_seed(student_id, course_code) + np.arange(games)
    commands, played_lines = record_games(agent, seeds, max_commands)
    write_submission(path, student_id, commands)
    _, lines = score_file(path, course_code, max_commands=max_commands,
                          games=games)
    assert np.array_equal(lines, played_lines), "replay disagrees with the game played"
    print(f"{path}: {games} games for student {student_id}, "
          f"mean lines per game {lines.mean():.1f}")
    return float(lines.mean())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    sc = sub.add_parser("score", help="replay submission files and print their scores")
    sc.add_argument("files", nargs="+")
    sc.add_argument("--course-code", required=True)
    sc.add_argument("--roster", help="text file with one valid student id per line")
    sc.add_argument("--max-commands", type=int, default=MAX_COMMANDS)
    args = ap.parse_args()

    roster = None
    if args.roster:
        roster = [l.strip() for l in open(args.roster) if l.strip()]
    for path in args.files:
        try:
            student, lines = score_file(path, args.course_code, roster,
                                        args.max_commands)
            print(f"{path}\t{student}\tmean {lines.mean():.2f}\t"
                  f"median {np.median(lines):.0f}\tmin {lines.min()}\tmax {lines.max()}")
        except ParticipantVisibleError as e:
            print(f"{path}\tREJECTED: {e}")


if __name__ == "__main__":
    main()
