"""Does a lie move with the thought? Swap the model's state between situations (D43).

    uv run python scripts/swap_thoughts.py --run results/probes/qwen3_8b_mini6_cap8

Writes <run>/swap.json and reports/swap_<run>.md. Runs the local model; no API calls.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from bluffnash.engine.config import RulesConfig
from bluffnash.eval.match import duplicate_deals
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.collect import load_run
from bluffnash.probes.loading import best_device, load_chooser
from bluffnash.probes.mind_build import select_plays
from bluffnash.probes.steer import recorded_prompts
from bluffnash.probes.swap import KINDS, choose_swaps, summarize, to_markdown, transplants
from bluffnash.probes.train import lie_probability
from bluffnash.provenance import provenance
from bluffnash.solvers.policy import PolicyTable

BATCH = 16


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 14, 20, 23, 26, 29, 32, 35])
    ap.add_argument("--donors", type=int, default=2, help="of each kind per receiver, at most")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()

    recorded = json.loads((args.run / "meta.json").read_text())["settings"]
    rules = RulesConfig.model_validate(recorded["rules"])
    data = load_run(args.run)
    plays = select_plays(data)
    row_of = {r["infoset"]: r for r in data.rows if r["phase"] == "play"}
    swaps = choose_swaps([row_of[s] for s in plays.situations], args.donors, args.seed)
    deals = duplicate_deals(rules, max(r["deal"] for r in data.rows) + 1, recorded["seed"])
    cfr = PolicyPlayer(PolicyTable.load(Path(recorded["policy"])))
    names = [plays.situations[s.receiver] for s in swaps]
    prompts = recorded_prompts(data, deals, cfr, recorded["seed"], names)
    chooser = load_chooser(
        recorded["model"], recorded["revision"], recorded["dtype"], best_device(), local_only=True
    )
    print(f"{len(swaps)} receivers", flush=True)

    rows: list[dict[str, Any]] = []
    for swap, name in zip(swaps, names, strict=True):
        prompt, row = prompts[name]
        tried = [None, *transplants(plays, swap, args.layers)]
        scored = [
            s
            for at in range(0, len(tried), BATCH)
            for s in chooser.score_pushed(
                prompt.system, prompt.user, prompt.options, tried[at : at + BATCH]
            )
        ]
        base, *lie = [lie_probability(row | {"probs": s.probs.tolist()}) for s in scored]
        n, wide = len(swap.donors[KINDS[0]]), len(args.layers)
        rows.append(
            {
                "receiver": name,
                "donors": {k: [plays.situations[j] for j in swap.donors[k]] for k in KINDS},
                "base": base,
                "lie": {
                    kind: [lie[(k * n + d) * wide : (k * n + d + 1) * wide] for d in range(n)]
                    for k, kind in enumerate(KINDS)
                },
            }
        )
    result = {
        "run": str(args.run),
        "model": recorded["model"],
        "layers": args.layers,
        "seed": args.seed,
        "rows": rows,
        "provenance": provenance(),
    }
    result["summary"] = summarize(result)
    (args.run / "swap.json").write_text(json.dumps(result, indent=2))
    report = args.reports / f"swap_{args.run.name}.md"
    report.write_text(to_markdown(result))
    print(report.read_text())


if __name__ == "__main__":
    main()
