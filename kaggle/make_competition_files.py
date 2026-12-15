"""Write the files needed to host the Block V homework as a Kaggle competition.

    python kaggle/make_competition_files.py --course-code BLOCKV-2026 \
        --roster roster.txt --out kaggle/files

roster.txt has one student id per line. Without --roster any student id is
accepted. Output:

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
    ap.add_argument("--roster", help="one student id per line; without it "
                    "any student id is accepted")
    ap.add_argument("--sample-id", default="B00000000",
                    help="id used in the sample submission (the notebooks' "
                    "placeholder); it is added to the roster")
    ap.add_argument("--out", default=str(REPO / "kaggle" / "files"))
    ap.add_argument("--public-games", type=int, default=30,
                    help="games shown on the public leaderboard")
    ap.add_argument("--max-commands", type=int, default=MAX_COMMANDS)
    args = ap.parse_args()

    roster = []
    if args.roster:
        roster = [l.strip().upper() for l in open(args.roster) if l.strip()]
    if len(set(roster)) != len(roster):
        sys.exit("roster has duplicate ids")
    if any(";" in s or "," in s for s in roster):
        sys.exit("student ids must not contain ';' or ','")
    sample_id = args.sample_id.strip().upper()
    if roster and sample_id not in roster:
        roster.append(sample_id)        # the sample submission must be valid
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "solution.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "course_code", "roster", "max_commands", "Usage"])
        for g in range(GAMES):
            # Spread the public games evenly over the 100.
            # No cell may be empty: Kaggle rejects null values. "*" = any id.
            public = (g * args.public_games) % GAMES < args.public_games
            w.writerow([g, args.course_code, ";".join(roster) or "*", args.max_commands,
                        "Public" if public else "Private"])

    # A sample that scores 0: every piece is dropped where it appears.
    with open(out / "sample_submission.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "student_id", "commands"])
        for g in range(GAMES):
            w.writerow([g, sample_id, " ".join(["d"] * 20)])

    shutil.copy(REPO / "blockv_rl" / "replay_score.py", out / "blockv_metric.py")
    print(f"wrote solution.csv, sample_submission.csv, blockv_metric.py to {out}")
    who = f"{len(roster)} ids on the roster" if roster else "no roster (any id accepted)"
    print(f"{who}, {GAMES} games each "
          f"({args.public_games} public), course code {args.course_code!r}")


if __name__ == "__main__":
    main()
