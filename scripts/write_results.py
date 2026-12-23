"""Write reports/results.md and its figures from the run outputs (Phase 8).

    uv run python scripts/write_results.py

Reads the solver, evaluation, adaptive and probe outputs under results/ (the defaults are the
runs the README reproduces) and writes reports/results.md and reports/figures/results_*.png.
"""

import argparse
import sys
from pathlib import Path

from bluffnash.provenance import provenance
from bluffnash.results import Inputs, figures, render

CFR = ["results/cfr/mini6_cap8", "results/cfr/mini6_cap10"]
EVALS = ["results/eval/bots_mini6_cap8", "results/eval/haiku55_mini6_cap8",
         "results/eval/sonnet55_mini6_cap8"]  # fmt: skip
ADAPTIVE = "results/adaptive/mini6_cap8"
PROBES = "results/probes/qwen3_8b_mini6_cap8/probes_qwen3_8b_mini6_cap8.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cfr", type=Path, nargs="*", default=[Path(p) for p in CFR])
    ap.add_argument("--evals", type=Path, nargs="*", default=[Path(p) for p in EVALS])
    ap.add_argument("--adaptive", type=Path, default=Path(ADAPTIVE))
    ap.add_argument("--probes", type=Path, default=Path(PROBES))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()

    inputs = Inputs.load(args.cfr, args.evals, args.adaptive, args.probes)
    for path in figures(inputs, args.reports / "figures"):
        print(f"wrote {path}")
    prov = provenance()
    commit = str(prov.get("git_commit"))[:8] + (
        ", uncommitted changes" if prov.get("git_dirty") else ""
    )
    command = "uv run python " + " ".join(sys.argv)
    (args.reports / "results.md").write_text(render(inputs, command, commit))
    print(f"wrote {args.reports / 'results.md'}")


if __name__ == "__main__":
    main()
