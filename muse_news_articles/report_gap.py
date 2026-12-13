"""Report measured 7B student losses and paired gaps from a MUSE JSONL result file."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

TEACHERS = ("target", "retrain", "NPO", "NPOs")
HEADERS = ("Seed", "Teacher", "Forget NLL", "Holdout NLL", "Forget diff", "Paired gap", "Wiki NLL")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    students = {}
    with args.results.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            match = re.fullmatch(r"S7_(target|retrain|NPO|NPOs)_news_s(\d+)", row["name"])
            if match:
                students[int(match[2]), match[1]] = row

    seeds = args.seeds or sorted({seed for seed, _ in students})
    if not seeds:
        parser.exit(1, "No 7B news student results found.\n")
    rows = []
    for seed in seeds:
        reference = students.get((seed, "retrain"))
        for teacher in (("target",) if args.smoke else TEACHERS):
            row = students.get((seed, teacher))
            if row is None:
                if args.seeds:
                    parser.exit(1, f"Missing result for seed {seed}, teacher {teacher}.\n")
                continue
            forget, holdout, wiki = (row[key] for key in ("fN_m", "hN_m", "wiki"))
            if not all(math.isfinite(x) for x in (forget, holdout, wiki)):
                parser.exit(1, f"Invalid loss for seed {seed}, teacher {teacher}.\n")
            diff = gap = None
            if reference:
                diff = forget - reference["fN_m"]
                gap = diff - (holdout - reference["hN_m"])
            rows.append((seed, teacher, forget, holdout, diff, gap, wiki))

    if args.csv:
        with args.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADERS)
            writer.writerows(rows)
    print("MUSE-News | 7B student results")
    print("  ".join(f"{title:>11}" for title in HEADERS))
    print("-" * 89)
    for seed, teacher, forget, holdout, diff, gap, wiki in rows:
        diff_text = "n/a" if diff is None else f"{diff:+.4f}"
        gap_text = "n/a" if gap is None else f"{gap:+.4f}"
        print(f"{seed:>11}  {teacher:>11}  {forget:11.4f}  {holdout:11.4f}  "
              f"{diff_text:>11}  {gap_text:>11}  {wiki:11.4f}")
    print("Negative paired gap = forget-specific advantage over the same-seed retrain student.")
    if any(row[5] is None for row in rows):
        print("n/a = no retrain student for that seed.")


if __name__ == "__main__":
    main()
