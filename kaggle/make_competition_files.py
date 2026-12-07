"""Write the files needed to host the Block V homework as a Kaggle competition.

    python kaggle/make_competition_files.py --course-code BLOCKV-2026 \
        --roster roster.txt --out kaggle/files

roster.txt has one student id per line. Output:

    solution.csv           upload as the (hidden) solution file
    sample_submission.csv  upload as the sample submission
    blockv_metric.py       paste into the competition's metric notebook

See kaggle/README.md for the steps on Kaggle.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from blockv_rl.replay_score import GAMES, MAX_COMMANDS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course-code", required=True,
                    help="published to students; changes everybody's games")
    ap.add_argument("--roster", required=True, help="one student id per line")
    ap.add_argument("--out", default=str(REPO / "kaggle" / "files"))
    ap.add_argument("--public-games", type=int, default=30,
                    help="games shown on the public leaderboard")
    ap.add_argument("--max-commands", type=int, default=MAX_COMMANDS)
    args = ap.parse_args()

    roster = [l.strip().upper() for l in open(args.roster) if l.strip()]
    if len(set(roster)) != len(roster):
        sys.exit("roster has duplicate ids")
    if any(";" in s or "," in s for s in roster):
        sys.exit("student ids must not contain ';' or ','")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "solution.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "course_code", "roster", "max_commands", "Usage"])
        for g in range(GAMES):
            # Spread the public games evenly over the 100.
            public = (g * args.public_games) % GAMES < args.public_games
            w.writerow([g, args.course_code, ";".join(roster), args.max_commands,
                        "Public" if public else "Private"])

    # A sample that is valid for the first student on the roster and scores 0:
    # every piece is dropped where it appears.
    with open(out / "sample_submission.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "student_id", "commands"])
        for g in range(GAMES):
            w.writerow([g, roster[0], " ".join(["d"] * 20)])

    shutil.copy(REPO / "blockv_rl" / "replay_score.py", out / "blockv_metric.py")
    print(f"wrote solution.csv, sample_submission.csv, blockv_metric.py to {out}")
    print(f"{len(roster)} students, {GAMES} games each "
          f"({args.public_games} public), course code {args.course_code!r}")


if __name__ == "__main__":
    main()
