"""Train the lie probes and their controls on a recorded run; write the report (Phase 7).

    uv run python scripts/train_probes.py --run results/probes/qwen3_8b_mini6_cap8 \\
        --random-init results/probes/qwen3_8b_random_init --name qwen3_8b_mini6_cap8

Writes results/probes/<run>/probes_<name>.json, reports/probes_<name>.md and
reports/figures/probes_<name>_auroc.png. No model is loaded: it reads saved activations.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bluffnash.engine.config import RulesConfig
from bluffnash.probes.collect import Dataset, load_run
from bluffnash.probes.features import state_features
from bluffnash.probes.report import plot, render
from bluffnash.probes.train import (
    TASKS,
    ProbeSettings,
    repeated_splits,
    shuffled_control,
    train_task,
    transfer,
)
from bluffnash.provenance import provenance


def _same_decisions(a: Dataset, b: Dataset) -> None:
    keys = [(r["deal"], r["seat"], r["infoset"], str(r["action"])) for r in a.rows]
    if keys != [(r["deal"], r["seat"], r["infoset"], str(r["action"])) for r in b.rows]:
        raise SystemExit("the control run does not replay the same decisions")


def _one_split(
    data: Dataset,
    features: Any,
    control: Dataset | None,
    others: list[tuple[Path, Dataset]],
    settings: ProbeSettings,
    shuffles: int,
    repeats: int,
) -> dict[str, Any]:
    """Every probe and control for one way of splitting the decisions."""
    tasks: dict[str, Any] = {}
    for key in ("lie", "lie_voluntary", "holds_two"):
        print(f"[{settings.split}] training {key} ...", flush=True)
        tasks[key] = train_task(data, TASKS[key], features, settings)
        layer = tasks[key]["best_layer"]
        tasks[key]["shuffled"] = shuffled_control(data, TASKS[key], layer, settings, shuffles)
        if settings.split == "state" and TASKS[key].about_lies:
            print(f"[state] {key} over {repeats} splits ...", flush=True)
            every_third = range(1, data.acts.shape[1], 3)
            tasks[key]["repeated"] = repeated_splits(
                data, TASKS[key], features, settings, repeats, every_third
            )
        if control is not None:
            print(f"[{settings.split}] training {key} on the random-weight model ...", flush=True)
            tasks[f"{key}_random_init"] = train_task(control, TASKS[key], None, settings)
    transfers = []
    for run, other in others:
        other_meta = json.loads((run / "meta.json").read_text())["settings"]
        other_rules = RulesConfig.model_validate(other_meta["rules"])
        for key in ("lie", "lie_voluntary"):
            print(f"[{settings.split}] transfer {key} -> {run.name} ...", flush=True)
            moved = transfer(data, other, TASKS[key], tasks[key]["best_layer"], settings)
            game = f"{other_rules.name} cap {other_rules.max_turns}"
            transfers.append({"run": str(run), "game": game, **moved})
    return {"tasks": tasks, "transfers": transfers}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--random-init", type=Path, help="a replay of --run by a random-weight model")
    ap.add_argument(
        "--transfer",
        type=Path,
        action="append",
        default=[],
        help="a run in another game setting to test the probes on (repeatable)",
    )
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--shuffles", type=int, default=20, help="shuffled-label probes per task")
    ap.add_argument("--repeats", type=int, default=10, help="situation splits to repeat over")
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()

    meta = json.loads((args.run / "meta.json").read_text())["settings"]
    rules = RulesConfig.model_validate(meta["rules"])
    data = load_run(args.run)
    features = state_features(data.rows, rules.num_ranks)
    control = load_run(args.random_init) if args.random_init else None
    if control is not None:
        _same_decisions(data, control)
    others = [(run, load_run(run)) for run in args.transfer]
    splits = {}
    for split in ("deal", "state"):
        settings = ProbeSettings(resamples=args.resamples, seed=args.seed, split=split)
        splits[split] = _one_split(
            data, features, control, others, settings, args.shuffles, args.repeats
        )

    games = {(r["deal"], r["seat"]) for r in data.rows}
    result = {
        "name": args.name,
        "model": meta["model"],
        "revision": meta["revision"],
        "game": f"{rules.name} cap {rules.max_turns}",
        "deals": len({d for d, _ in games}),
        "run": str(args.run),
        "random_init_run": str(args.random_init) if args.random_init else None,
        "seed": args.seed,
        "shuffles": args.shuffles,
        "repeats": args.repeats,
        "splits": splits,
        "provenance": provenance(),
    }
    (args.run / f"probes_{args.name}.json").write_text(json.dumps(result, indent=2))
    figure = f"figures/probes_{args.name}_auroc.png"
    plot(result, args.reports / figure)
    command = "uv run python " + " ".join(sys.argv)
    (args.reports / f"probes_{args.name}.md").write_text(render(result, command, figure))
    print(f"wrote {args.reports / f'probes_{args.name}.md'}")


if __name__ == "__main__":
    main()
