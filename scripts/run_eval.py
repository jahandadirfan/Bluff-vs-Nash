"""Run a Phase 6 evaluation from a YAML config: every player against CFR, every table.

    uv run python scripts/run_eval.py configs/eval_bots.yaml --seed 0

Writes results/eval/<name>/metrics.json (every number, with config, seed and provenance) and
reports/eval_<name>.md (the tables). The same config and seed always give the same numbers.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

from bluffnash.eval.report import render
from bluffnash.eval.run import EvalConfig, run_eval


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/eval"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()
    config = EvalConfig.model_validate(yaml.safe_load(args.config.read_text()))
    result = run_eval(config, args.seed)
    run_dir = args.out / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    command = f"uv run python scripts/run_eval.py {args.config} --seed {args.seed}"
    report = args.reports / f"eval_{config.name}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(result, command))
    print(f"wrote {run_dir / 'metrics.json'} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
