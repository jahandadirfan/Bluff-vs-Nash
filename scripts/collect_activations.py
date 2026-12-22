"""Play a local open model against CFR on duplicate deals, keeping its activations at every
decision for the lie probes (Phase 7). Runs on this machine; no API calls.

    uv run python scripts/collect_activations.py --deals 20 --name qwen3_8b_pilot

Writes results/probes/<name>/ (see bluffnash.probes.collect). Stop it any time: rerunning the
same command resumes after the last finished game.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bluffnash.engine.config import get_config
from bluffnash.eval.match import duplicate_deals
from bluffnash.llm.prompt import PROMPT_VERSION
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.chooser import Chooser
from bluffnash.probes.collect import collect, load_run
from bluffnash.probes.player import ProbePlayer
from bluffnash.provenance import provenance
from bluffnash.solvers.policy import PolicyTable

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="run every prompt in full instead of reusing the shared rules part (slower)",
    )
    ap.add_argument("--config", default="mini6")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--policy", type=Path, default=Path("results/cfr/mini6_cap8/policy.npz"))
    ap.add_argument("--deals", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/probes"))
    args = ap.parse_args()
    if args.deals < 1:
        ap.error("--deals must be at least 1")

    rules = get_config(args.config, max_turns=args.max_turns)
    table = PolicyTable.load(args.policy)
    if table.config != rules:
        ap.error(f"{args.policy} was solved for different rules")
    settings = {
        "model": args.model,
        "revision": args.revision,
        "dtype": args.dtype,
        "reuse_prefix": not args.no_prefix_cache,
        "rules": rules.model_dump(),
        "policy": str(args.policy),
        "seed": args.seed,
        "prompt_version": PROMPT_VERSION,
    }
    meta = {"settings": settings, "device": args.device, "provenance": provenance()}

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=DTYPES[args.dtype]
    )
    chooser = Chooser(model.to(args.device).eval(), tok, reuse_prefix=not args.no_prefix_cache)
    player = ProbePlayer(chooser)
    run_dir = args.out / args.name
    deals = duplicate_deals(rules, args.deals, args.seed)
    start = time.time()
    decisions = 0
    for game in collect(run_dir, deals, player, PolicyPlayer(table), args.seed, meta):
        decisions += len(game.rows)
        rate = (time.time() - start) / max(decisions, 1)
        print(
            f"deal {game.deal_index} seat {game.seat}: return {game.player_return:+.0f}, "
            f"{len(game.rows)} decisions ({rate:.2f}s each)",
            flush=True,
        )
    summary = summarize(load_run(run_dir).rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What the pilot must show: enough voluntary lies to train a probe on, and a model that
    follows the answer format (option_mass near 1)."""
    plays = [r for r in rows if r["phase"] == "play" and r["is_lie"] is not None]
    voluntary = [r for r in plays if not r["forced"]]
    lie_prob = [
        sum(p for a, p in zip(r["legal"], r["probs"], strict=True)
            if a["cards"][a["claim"]] != sum(a["cards"]))
        for r in voluntary
    ]  # fmt: skip
    return {
        "decisions": len(rows),
        "plays": len(plays),
        "voluntary_plays": len(voluntary),
        "voluntary_lies": sum(bool(r["is_lie"]) for r in voluntary),
        "forced_lies": sum(bool(r["is_lie"]) for r in plays if r["forced"]),
        "mean_lie_probability_voluntary": float(np.mean(lie_prob)) if lie_prob else None,
        "calls": sum(r["action"]["type"] == "challenge" for r in rows),
        "challenge_decisions": sum(r["phase"] == "challenge" for r in rows),
        "min_option_mass": min((r["option_mass"] for r in rows), default=None),
    }


if __name__ == "__main__":
    main()
