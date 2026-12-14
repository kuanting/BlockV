"""Replay submissions: the plain-Python scorer must agree with the engine,
and tampered files must never gain lines or crash the scorer."""

import numpy as np
import pandas as pd
import pytest

from blockv_rl import engine as E
from blockv_rl import replay as R
from blockv_rl import replay_score as S
from blockv_rl.agent import play_games
from blockv_rl.batch import K, linear_scores
from blockv_rl.features import BCTS_START

COURSE = "TEST-COURSE"


class Heuristic:
    S = 10

    def act(self, env):
        s = np.zeros((env.n, K))
        linear_scores(env.boards, env.cur, env.cand_rows, env.cand_info,
                      env.count, BCTS_START, s)
        s[np.arange(K)[None] >= env.count[:, None]] = -1e18
        return s.argmax(1), None


def test_scorer_matches_engine_on_random_commands():
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(1000):
        ref, mine = E.Game(), S.Game(seed)
        stream = S.piece_stream(seed)
        ref.start(next(stream), next(stream))
        pending = next(stream)
        for _ in range(400):
            assert ref.game_over == mine.over
            if mine.over:
                break
            assert list(ref.rows) == mine.rows and ref.lines == mine.lines
            assert (ref.st[E.CUR], ref.st[E.ROT], ref.st[E.X], ref.st[E.Y]) == \
                (mine.cur, mine.rot, mine.x, mine.y)
            kind = rng.choice(3, p=[0.45, 0.25, 0.30])
            if kind == 0:
                a = int(rng.integers(-6, 7))
                cmd = (E.CMD_MOVE, a, 1)
                mine.move(a)
            elif kind == 1:
                a, b = int(rng.integers(0, 2)), int(rng.integers(1, 4))
                cmd = (E.CMD_ROTATE, a, b)
                mine.rotate(a, b)
            else:
                cmd = (E.CMD_DROP, 0, 1)
                mine.drop()
            if ref.send(*cmd, new_next=pending):
                pending = next(stream)
            checked += 1
    assert checked > 20_000


@pytest.fixture(scope="module")
def recorded():
    seeds = S.student_seed("B001", COURSE) + np.arange(20)
    commands, lines = R.record_games(Heuristic(), seeds)
    return seeds, commands, lines


def test_replay_equals_play(recorded):
    seeds, commands, lines = recorded
    replayed = [S.replay_game(int(s), c) for s, c in zip(seeds, commands)]
    assert replayed == list(lines)
    # ... and equals the same agent playing in the batch simulator.
    batch_lines, _, _ = play_games(Heuristic(), seeds)
    assert list(batch_lines) == list(lines)
    assert lines.mean() > 20


def test_tampering_never_helps(recorded, tmp_path):
    seeds, commands, lines = recorded
    seed, text, true = int(seeds[0]), commands[0], int(lines[0])
    toks = text.split()
    assert S.replay_game(seed, text + " d d m3 r0 d") == true       # after game over
    assert S.replay_game(seed, " ".join(toks[:50]) + " lines=9999 d d") <= true
    assert S.replay_game(seed, "new_piece 3 start d") == 0
    assert S.replay_game(seed, "m999 r7 r0x9 d") == 0
    assert S.replay_game(seed, "") == 0
    assert S.replay_game(seed, None) == 0
    assert S.replay_game(seed, float("nan")) == 0
    assert S.replay_game(seed, text, max_commands=30) <= true
    assert S.replay_game(seed, text, max_commands=0) == 0
    # Somebody else's games under this id: the pieces differ, the score collapses.
    other = S.student_seed("B002", COURSE)
    stolen = np.mean([S.replay_game(other + g, c) for g, c in enumerate(commands)])
    assert stolen < 0.2 * lines.mean()


def test_score_file_and_metric(recorded, tmp_path):
    seeds, commands, lines = recorded
    path = tmp_path / "submission.csv"
    R.write_submission(path, "b001", commands)
    student, got = R.score_file(path, COURSE, roster=["B001", "B002"], games=20)
    assert student == "B001" and list(got) == list(lines)
    with pytest.raises(S.ParticipantVisibleError):
        R.score_file(path, COURSE, roster=["B002"], games=20)

    sol = pd.DataFrame({"game_id": range(20), "course_code": COURSE,
                        "roster": "B001;B002", "max_commands": 10_000})
    sub = pd.read_csv(path)
    assert S.score(sol, sub, "game_id") == pytest.approx(lines.mean())
    # Kaggle scores the public and private games separately.
    assert S.score(sol.iloc[:5], sub, "game_id") == pytest.approx(lines[:5].mean())
    # Missing games score 0; unknown ids and mixed ids are rejected.
    assert S.score(sol, sub.iloc[:10], "game_id") == pytest.approx(lines[:10].sum() / 20)
    with pytest.raises(S.ParticipantVisibleError):
        S.score(sol, sub.assign(student_id="X999"), "game_id")
    mixed = sub.copy()
    mixed.loc[3, "student_id"] = "B002"
    with pytest.raises(S.ParticipantVisibleError):
        S.score(sol, mixed, "game_id")
    with pytest.raises(S.ParticipantVisibleError):
        S.score(sol, pd.concat([sub, sub.iloc[:1]]), "game_id")
    with pytest.raises(S.ParticipantVisibleError):
        S.score(sol, sub.drop(columns="commands"), "game_id")


def test_metric_as_kaggle_reads_it(tmp_path):
    """pandas' default reading: an empty roster becomes NaN and an all-digit
    student id becomes a number without its leading zeros."""
    import pandas as pd
    from blockv_rl import replay_score as RS

    sid, code = "00123", "T"
    sol = tmp_path / "solution.csv"
    sub = tmp_path / "submission.csv"
    sol.write_text("game_id,course_code,roster,max_commands\n"
                   + "".join(f"{g},{code},,100\n" for g in range(3)))
    sub.write_text("game_id,student_id,commands\n"
                   + "".join(f"{g},{sid},d d d d\n" for g in range(3)))
    a = RS.score(pd.read_csv(sol), pd.read_csv(sub), "game_id")
    b = RS.score(pd.read_csv(sol, dtype=str, keep_default_na=False),
                 pd.read_csv(sub, dtype={"student_id": str}), "game_id")
    assert a == b
    assert RS.student_seed("00123", code) == RS.student_seed(123, code)
    sol.write_text("game_id,course_code,roster,max_commands\n"
                   + "".join(f"{g},{code},00123;B1,100\n" for g in range(3)))
    assert RS.score(pd.read_csv(sol), pd.read_csv(sub), "game_id") == a
