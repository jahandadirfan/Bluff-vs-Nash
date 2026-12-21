"""Play an LLM against the CFR equilibrium on duplicate deals and record every decision.

    # free dry run (a scripted "model" picking deterministic pseudo-random moves):
    uv run python scripts/run_llm_match.py --backend scripted --min-decisions 200
    # a real model (needs ANTHROPIC_API_KEY in the shell or in .env, or `ant auth login`;
    # spends money up to --budget):
    uv run python scripts/run_llm_match.py --backend anthropic --model claude-haiku-5-5 \\
        --min-decisions 200 --budget 2

Writes results/llm/<run>/: decisions.jsonl (one row per LLM decision), games.jsonl (full game logs
and results), summary.json (headline numbers, settings, spend, provenance). Responses are cached in
results/llm/cache.sqlite, so rerunning the same command costs nothing and gives the same games.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anthropic

from bluffnash.engine.config import get_config
from bluffnash.eval.llm_match import MatchGame, duplicate_deals, play_match, summarize
from bluffnash.llm.backend import AnthropicBackend, Backend, Message, ScriptedBackend
from bluffnash.llm.client import BudgetExceededError, LLMClient, ResponseCache
from bluffnash.llm.env import load_env_file
from bluffnash.llm.prompt import PROMPT_VERSION
from bluffnash.players.llm_player import LLMPlayer
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.provenance import provenance
from bluffnash.solvers.policy import PolicyTable

MAX_DEALS = 10_000


def scripted_reply(_: str, messages: Sequence[Message], sample: int) -> str:
    """Deterministic pseudo-random legal move, from a hash of the prompt."""
    options = sum(1 for line in messages[0][1].splitlines() if line[:1].isdigit())
    digest = hashlib.sha256(f"{messages[0][1]}|{sample}".encode()).digest()
    return json.dumps({"choice": 1 + digest[0] % options})


def make_backend(args: argparse.Namespace) -> Backend:
    if args.backend == "scripted":
        return ScriptedBackend(scripted_reply)
    return AnthropicBackend(args.model, effort=args.effort, max_tokens=args.max_tokens)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="mini6")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--policy", type=Path, default=Path("results/cfr/mini6_cap8/policy.npz"))
    ap.add_argument("--backend", choices=["scripted", "anthropic"], default="scripted")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-tokens", type=int, default=16_000)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--min-decisions", type=int, default=200)
    ap.add_argument(
        "--deals", type=int, help="play exactly this many deals (overrides --min-decisions)"
    )
    ap.add_argument("--seed", type=int, default=0, help="deals use seed, move sampling seed+1")
    ap.add_argument("--budget", type=float, default=1.0, help="US dollars of new API calls")
    ap.add_argument("--name", help="run directory name (default: from backend and model)")
    ap.add_argument("--out", type=Path, default=Path("results/llm"))
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    args = ap.parse_args()
    load_env_file()  # ANTHROPIC_API_KEY may live in the gitignored .env
    if args.min_decisions < 1 or args.max_retries < 0 or args.budget < 0:
        ap.error("--min-decisions >= 1, --max-retries >= 0 and --budget >= 0 are required")
    if args.deals is not None and not 1 <= args.deals <= MAX_DEALS:
        ap.error(f"--deals must be between 1 and {MAX_DEALS}")

    config = get_config(args.config, max_turns=args.max_turns)
    table = PolicyTable.load(args.policy)
    if table.config != config:
        ap.error(f"{args.policy} was solved for different rules than --config/--max-turns")
    backend = make_backend(args)
    client = LLMClient(backend, ResponseCache(args.out / "cache.sqlite"), args.budget)
    player = LLMPlayer(client, max_retries=args.max_retries)
    model_name = "scripted" if args.backend == "scripted" else args.model
    run_dir = args.out / (args.name or f"{model_name}_{args.config}_cap{args.max_turns}")
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        ap.error(f"{run_dir} already has results; pass --overwrite or --name")
    run_dir.mkdir(parents=True, exist_ok=True)

    games: list[MatchGame] = []
    stopped = "done"
    deals = duplicate_deals(config, args.deals or MAX_DEALS, seed=args.seed)
    with (run_dir / "decisions.jsonl").open("w") as dec, (run_dir / "games.jsonl").open("w") as gl:
        try:
            for game in play_match(deals, player, PolicyPlayer(table), seed=args.seed + 1):
                games.append(game)
                for row in game.rows:
                    dec.write(json.dumps({"deal": game.deal_index, **row}) + "\n")
                gl.write(json.dumps(game_record(game)) + "\n")
                decisions = sum(len(g.rows) for g in games)
                if args.deals is None and game.seat == 1 and decisions >= args.min_decisions:
                    break  # stop only after both seats of a deal
        except BudgetExceededError as err:
            stopped = f"budget: {err}"
            print(f"stopped early: {err}", file=sys.stderr)
        except anthropic.APIError as err:  # SDK already retried; keep what was played
            stopped = f"api_error: {type(err).__name__}: {err}"
            print(f"stopped early: {stopped}", file=sys.stderr)

    summary = {
        **summarize(games),
        "stopped": stopped,
        "spend": {
            "usd": client.spend.usd,
            "calls": client.spend.calls,
            "cached_calls": client.spend.cached_calls,
            "tokens": client.spend.usage,
            "price_per_mtok": client.price.__dict__,
        },
        "settings": {
            "args": {k: str(v) for k, v in vars(args).items()},
            "backend": backend.fingerprint(),
            "prompt_version": PROMPT_VERSION,
            "rules": config.model_dump(),
            "policy_meta": {k: table.meta.get(k) for k in ("iterations", "exploitability")},
        },
        "provenance": provenance(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in list(summary)[:12]}, indent=2))
    print(f"spent ${client.spend.usd:.4f} on {client.spend.calls} calls -> {run_dir}")


def game_record(game: MatchGame) -> dict[str, Any]:
    return {
        "deal": game.deal_index,
        "llm_seat": game.seat,
        "returns": list(game.result.returns),
        "log": json.loads(game.result.log.to_json()),
    }


if __name__ == "__main__":
    main()
