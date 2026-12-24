"""Does pushing the model along its lying direction make it lie? (D42)

    uv run python scripts/steer_lies.py --run results/probes/qwen3_8b_mini6_cap8

Pushes the answer token's state at one layer, on recorded situations where honesty was possible and
the model was undecided, along the lying direction and along controls of the same length (the same
direction computed with shuffled labels). Writes <run>/steering.json and reports/steering_<run>.md.
Runs the local model; no API calls.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bluffnash.engine.config import RulesConfig
from bluffnash.eval.match import duplicate_deals
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.collect import load_run
from bluffnash.probes.loading import best_device, load_chooser
from bluffnash.probes.mind_build import BuildSettings, assign_folds, select_plays
from bluffnash.probes.steer import directions, pushes, recorded_prompts, summarize, to_markdown
from bluffnash.probes.train import lie_probability
from bluffnash.provenance import provenance
from bluffnash.solvers.policy import PolicyTable

BATCH = 16


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[20])
    ap.add_argument("--strengths", type=float, nargs="+", default=[2, 4, 8])
    ap.add_argument("--controls", type=int, default=20)
    ap.add_argument("--undecided", type=float, default=0.02, help="lie probability within [u, 1-u]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()
    if any(s <= 0 for s in args.strengths):
        ap.error("strengths are positive: each is tried in both directions")

    recorded = json.loads((args.run / "meta.json").read_text())["settings"]
    rules = RulesConfig.model_validate(recorded["rules"])
    data = load_run(args.run)
    plays = select_plays(data)
    fold = assign_folds(len(plays.situations), BuildSettings())
    torn = (plays.lie_prob >= args.undecided) & (plays.lie_prob <= 1 - args.undecided)
    chosen = np.nonzero(~plays.forced & torn)[0]
    deals = duplicate_deals(rules, max(r["deal"] for r in data.rows) + 1, recorded["seed"])
    cfr = PolicyPlayer(PolicyTable.load(Path(recorded["policy"])))
    prompts = recorded_prompts(
        data, deals, cfr, recorded["seed"], [plays.situations[i] for i in chosen]
    )
    lines = {
        layer: directions(plays, fold, layer, args.controls, args.seed) for layer in args.layers
    }
    signed = [sign * s for s in args.strengths for sign in (-1, 1)]
    chooser = load_chooser(
        recorded["model"], recorded["revision"], recorded["dtype"], best_device(), local_only=True
    )
    print(f"{len(chosen)} situations", flush=True)

    rows: list[dict[str, Any]] = []
    for i in chosen:
        prompt, row = prompts[plays.situations[i]]
        tried = [p for n in args.layers for p in pushes(lines[n], int(fold[i]), n, signed)]
        scored = [
            s
            for at in range(0, len(tried) + 1, BATCH)
            for s in chooser.score_pushed(
                prompt.system, prompt.user, prompt.options, [None, *tried][at : at + BATCH]
            )
        ]
        lie = [lie_probability(row | {"probs": s.probs.tolist()}) for s in scored]
        shape = (len(args.layers), 1 + args.controls, len(args.strengths), 2)
        rows.append(
            {
                "situation": plays.situations[i],
                "base": lie[0],
                "lie": np.reshape(lie[1:], shape).tolist(),
                "mass": np.reshape([s.option_mass for s in scored[1:]], shape).tolist(),
            }
        )
    result = {
        "run": str(args.run),
        "model": recorded["model"],
        "layers": args.layers,
        "strengths": args.strengths,
        "controls": args.controls,
        "undecided": args.undecided,
        "seed": args.seed,
        "rows": rows,
        "provenance": provenance(),
    }
    result["summary"] = summarize(result)
    (args.run / "steering.json").write_text(json.dumps(result, indent=2))
    report = args.reports / f"steering_{args.run.name}.md"
    report.write_text(to_markdown(result))
    print(report.read_text())


if __name__ == "__main__":
    main()
