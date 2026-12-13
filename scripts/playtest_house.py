"""Bot-vs-bot playtests of the house rules: how long games run and what happens in them.

    uv run python scripts/playtest_house.py --games 300

Bots are rule-of-thumb players with a spread of bluff and call rates (a table of different
styles), so lengths are indicative of real play, not exact. Writes reports/house_playtest.md.
"""

import argparse
from pathlib import Path

import numpy as np

from bluffnash.engine.actions import Challenge, Play
from bluffnash.engine.events import SetAsideEvent
from bluffnash.engine.house.bots import ThumbBot
from bluffnash.engine.house.play import play_game
from bluffnash.engine.house.rules import house_config
from bluffnash.provenance import house_fingerprint


def table(n: int, rng: np.random.Generator) -> list[ThumbBot]:
    return [
        ThumbBot(bluff_rate=float(rng.uniform(0.05, 0.5)), call_rate=float(rng.uniform(0.1, 0.5)))
        for _ in range(n)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("reports/house_playtest.md"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    lines = [
        "# House rules playtest (rule-of-thumb bots)",
        "",
        f"{args.games} games per table size, seed {args.seed}. Bots differ in bluff rate (5-50%)"
        " and call rate (10-50%). A decision is one action: play, call or pass.",
        "",
        "| players | decisions: median | p90 | max | plays | calls | set-asides |"
        " calls that caught a bluff | capped |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in (5, 6, 7):
        config = house_config(num_players=n)
        stats: dict[str, list[float]] = {k: [] for k in ("len", "play", "call", "aside", "caught")}
        capped = 0
        for _ in range(args.games):
            result = play_game(config, table(n, rng), rng)
            acts = result.log.actions
            stats["len"].append(len(acts))
            stats["play"].append(sum(isinstance(a, Play) for a in acts))
            stats["call"].append(sum(isinstance(a, Challenge) for a in acts))
            history = result.final_state.history
            stats["aside"].append(sum(isinstance(e, SetAsideEvent) for e in history))
            calls = [r for r in result.records if r.called]
            stats["caught"].append(sum(bool(r.claim_was_lie) for r in calls) / max(len(calls), 1))
            capped += len(result.final_state.finished) < n - 1
        length = np.array(stats["len"])
        mean = {k: float(np.mean(v)) for k, v in stats.items()}
        lines.append(
            f"| {n} | {np.median(length):.0f} | {np.percentile(length, 90):.0f} | "
            f"{length.max()} | {mean['play']:.0f} | {mean['call']:.0f} | {mean['aside']:.1f} | "
            f"{mean['caught']:.0%} | {capped}/{args.games} |"
        )
    lines += ["", f"House-rules engine fingerprint: `{house_fingerprint()}`"]
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
