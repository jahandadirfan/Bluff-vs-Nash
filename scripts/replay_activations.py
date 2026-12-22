"""Replay a recorded probe run with another model reading every prompt: the same games and moves,
that model's activations. For controls such as a randomly initialised copy of the architecture.

    uv run python scripts/replay_activations.py --source results/probes/qwen3_8b_mini6_cap8 \\
        --random-init 0 --name qwen3_8b_random_init

Writes results/probes/<name>/ in the same format; resumes like collect_activations.py.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from bluffnash.engine.config import RulesConfig
from bluffnash.eval.match import duplicate_deals
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.chooser import Chooser
from bluffnash.probes.collect import collect, load_run, rows_by_game
from bluffnash.probes.player import ReplayPlayer
from bluffnash.provenance import provenance
from bluffnash.solvers.policy import PolicyTable

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def random_model(name: str, revision: str, dtype: torch.dtype, device: str, seed: int) -> Any:
    """The architecture of ``name`` with fresh random weights, built on ``device`` directly (a
    CPU copy first would need twice the memory), from a seeded generator that leaves the global
    random state as it was."""
    config = AutoConfig.from_pretrained(name, revision=revision)
    with torch.random.fork_rng(devices=[], device_type=device if device != "cpu" else None):
        torch.manual_seed(seed)
        if device == "mps":
            torch.mps.manual_seed(seed)
        with torch.device(device):
            return AutoModelForCausalLM.from_config(config, dtype=dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="a run from collect_activations.py")
    ap.add_argument("--random-init", type=int, metavar="SEED", help="random weights, this seed")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/probes"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    if args.random_init is None:
        ap.error("say which model reads the prompts (so far: --random-init SEED)")

    source_meta = json.loads((args.source / "meta.json").read_text())
    src = source_meta["settings"]
    games = [json.loads(line) for line in (args.source / "games.jsonl").read_text().splitlines()]
    deals_played = 1 + max(g["deal"] for g in games)
    rules = RulesConfig.model_validate(src["rules"])
    settings = src | {
        "replay_of": str(args.source),
        "weights": f"random init, seed {args.random_init}",
    }
    meta = {"settings": settings, "device": args.device, "provenance": provenance()}

    dtype = DTYPES[src["dtype"]]
    tok = AutoTokenizer.from_pretrained(src["model"], revision=src["revision"])
    model = random_model(src["model"], src["revision"], dtype, args.device, args.random_init)
    chooser = Chooser(model.eval(), tok, reuse_prefix=src.get("reuse_prefix", True))
    recorded = rows_by_game(load_run(args.source))
    player = ReplayPlayer(chooser)
    cfr = PolicyPlayer(PolicyTable.load(Path(src["policy"])))
    deals = duplicate_deals(rules, deals_played, src["seed"])
    run = collect(
        args.out / args.name,
        deals,
        player,
        cfr,
        src["seed"],
        meta,
        before_game=lambda d, s: player.start(recorded[(d, s)]),
    )
    for n, game in enumerate(run, start=1):
        if n % 50 == 0:
            print(f"{n} games replayed (deal {game.deal_index})", flush=True)
    print(f"done: {args.out / args.name}")


if __name__ == "__main__":
    main()
