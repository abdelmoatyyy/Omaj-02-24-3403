"""Compare results/summary.json with the reported numbers in results/expected.json.

Usage: python -m src.check              compare (exit code 1 if something differs)
       python -m src.check --tolerance 0.02   after retraining, where small differences are normal
       python -m src.check --update     store the current numbers as the reported ones
"""
import argparse
import json
import shutil
import sys

from .config import RESULTS


def flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{prefix}{k} / ")
        elif isinstance(v, (int, float)):
            yield f"{prefix}{k}", v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tolerance", type=float, default=0.001)
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    new, ref = RESULTS / "summary.json", RESULTS / "expected.json"
    if args.update:
        shutil.copy(new, ref)
        return print("results/expected.json updated")
    a, b = json.load(open(new)), json.load(open(ref))
    skip = ("weights", "neg_offset") if args.tolerance > 0.001 else ()      # these choices may change after retraining
    got, bad = dict(flat(a)), 0
    for k, want in flat(b):
        if k.startswith(skip) if skip else False:
            continue
        have = got.get(k)
        ok = have is not None and abs(have - want) <= args.tolerance
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {k:40s} expected {want:.4f}  got {'missing' if have is None else f'{have:.4f}'}")
    if a["models"] != b["models"]:
        bad += 1
        print("DIFF models:", a["models"], "expected", b["models"])
    print("REPRODUCED" if not bad else f"NOT REPRODUCED: {bad} differences")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
