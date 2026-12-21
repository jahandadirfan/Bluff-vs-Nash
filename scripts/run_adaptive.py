"""Run Phase 6b from a YAML config: the adaptive exploiter against every test opponent.

    uv run python scripts/run_adaptive.py configs/adaptive.yaml --seed 0

Writes results/adaptive/<name>/metrics.json (every number, with config, seed and provenance) and
reports/adaptive_<name>.md. No API calls: LLM opponents are imitations built from recorded runs.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

from bluffnash.adaptive.report import render
from bluffnash.adaptive.run import AdaptiveConfig, run_adaptive


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/adaptive"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()
    config = AdaptiveConfig.model_validate(yaml.safe_load(args.config.read_text()))
    result = run_adaptive(config, args.seed)
    run_dir = args.out / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    command = f"uv run python scripts/run_adaptive.py {args.config} --seed {args.seed}"
    report = args.reports / f"adaptive_{config.name}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(result, command))
    print(f"wrote {run_dir / 'metrics.json'} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
