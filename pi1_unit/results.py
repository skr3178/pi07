"""Simulator results table: success and progress per arm, paired against a reference arm on the same (task, start) pairs.
python pi1_unit/results.py REF ARM [ARM ...]   (names of folders in artifacts/pi1_unit/rollouts)"""
import json, sys
from pathlib import Path
import numpy as np

RO = Path(__file__).resolve().parent.parent / "artifacts/pi1_unit/rollouts"


def load(name):
    d = json.loads((RO / name / "report.json").read_text()); return {(e["task"], e["init"]): (float(e["success"]), e["progress"]) for e in d["episodes"]}


def ci(x, n=10000, seed=0):
    """Mean and 95% bootstrap interval."""
    x = np.asarray(x); b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1); return x.mean(), *np.quantile(b, [.025, .975])


def plan_skips(name):
    E = json.loads((RO / name / "report.json").read_text())["episodes"]; s = [not t[1].startswith("Plan:") for e in E for t in e["text"] if t[1] or t[2]]
    return float(np.mean(s)) if s else float("nan")


def main(ref, arms):
    R = load(ref); print(f"| arm | episodes | success % (95% CI) | progress % | Δ success vs {ref} (paired 95% CI) | plan steps without a plan |\n|---|---|---|---|---|---|")
    for a in [ref] + arms:
        A = load(a); k = sorted(set(A) & set(R)); s = [A[i][0] for i in k]; p = [A[i][1] for i in k]; m, lo, hi = ci(s)
        d = "–" if a == ref else "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * v for v in ci([A[i][0] - R[i][0] for i in k])))
        print(f"| {a} | {len(k)} | {100 * m:.1f} ({100 * lo:.1f}–{100 * hi:.1f}) | {100 * np.mean(p):.1f} | {d} | {100 * plan_skips(a):.0f}% |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
