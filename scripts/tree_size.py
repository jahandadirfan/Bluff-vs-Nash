"""Measure MiniBluff game-tree sizes, to decide which configs full-tree CFR can solve on a laptop.

Usage:
    uv run python scripts/tree_size.py                       # mini6/8/10 at cap and cap+4
    uv run python scripts/tree_size.py --configs mini6 --cap-extra 0
    uv run python scripts/tree_size.py --write reports/tree_sizes.md
    uv run python scripts/tree_size.py --configs mini6 --players 3 --caps 6 8 10 --draws 2000

Counts, per config and turn cap:
  deals        distinct deals (chance outcomes)
  histories    decision nodes (paths from the root), by player, and terminal nodes. Counted with
               memoisation: states that differ only in their history have identical subtrees, so
               each distinct position is expanded once and counts are summed.
  infosets     perfect-recall information sets per player and their (infoset, action) pairs, i.e.
               the size of CFR's regret and strategy tables. Needs every history enumerated, so it
               runs only below --infoset-limit decision nodes.
  draws        with --draws N: the share of N uniformly random games that hit the turn cap
               (seeded), a rough sign of whether the cap cuts games short.

Rule overrides (--players, --ranks, --suits, --hand) reshape a preset, e.g. into a 3-player variant.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bluffnash.engine.config import RulesConfig, get_config
from bluffnash.engine.state import apply, legal_actions, new_game
from bluffnash.spiel.minibluff import enumerate_deals
from bluffnash.spiel.treesize import count_histories, count_infosets

sys.setrecursionlimit(100_000)


@dataclass
class Sizes:
    name: str
    max_turns: int
    deals: int
    decisions: tuple[int, ...]
    terminals: int
    infosets: tuple[int, ...] | None
    infoset_actions: int | None
    draws: float | None
    seconds: float


def random_draw_rate(config: RulesConfig, games: int, seed: int = 0) -> float:
    """Share of uniformly random games that reach the turn cap without a winner."""
    rng = np.random.default_rng(seed)
    deals = enumerate_deals(config)
    draws = 0
    for _ in range(games):
        deal = deals[int(rng.integers(len(deals)))]
        state = new_game(config, deal.hands, deal.dead)
        while not state.is_terminal:
            moves = legal_actions(state)
            state = apply(state, moves[int(rng.integers(len(moves)))])
        draws += state.winner is None
    return draws / games


def measure(
    name: str, max_turns: int, infoset_limit: int, draw_games: int, overrides: dict[str, Any]
) -> Sizes:
    config = get_config(name, max_turns=max_turns, **overrides)
    start = time.perf_counter()
    decisions, terminals = count_histories(config)
    infosets, pairs = (None, None)
    if sum(decisions) <= infoset_limit:
        infosets, pairs = count_infosets(config)
    return Sizes(
        name=name,
        max_turns=config.max_turns,
        deals=len(enumerate_deals(config)),
        decisions=decisions,
        terminals=terminals,
        infosets=infosets,
        infoset_actions=pairs,
        draws=random_draw_rate(config, draw_games) if draw_games else None,
        seconds=time.perf_counter() - start,
    )


def fmt(x: int | None) -> str:
    return "—" if x is None else f"{x:,}"


def markdown(rows: list[Sizes], infoset_limit: int) -> str:
    lines = [
        "| Config | Cap | Deals | Decision nodes (p0 / p1) | Terminal nodes | Info sets (p0 / p1) "
        "| Infoset-action pairs | Random-play draws | Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dec = " / ".join(fmt(d) for d in r.decisions)
        inf = " / ".join(fmt(i) for i in r.infosets) if r.infosets else "—"
        draws = "—" if r.draws is None else f"{r.draws:.1%}"
        lines.append(
            f"| {r.name} | {r.max_turns} | {fmt(r.deals)} | {dec} | {fmt(r.terminals)} | {inf} "
            f"| {fmt(r.infoset_actions)} | {draws} | {r.seconds:.1f}s |"
        )
    lines.append(
        f"\nInfo sets are counted only when total decision nodes ≤ {infoset_limit:,} "
        "(they need every history enumerated)."
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["mini6", "mini8", "mini10"])
    parser.add_argument("--cap-extra", nargs="+", type=int, default=[0, 4])
    parser.add_argument(
        "--caps", nargs="+", type=int, help="explicit turn caps (overrides --cap-extra)"
    )
    parser.add_argument("--infoset-limit", type=int, default=3_000_000)
    parser.add_argument("--draws", type=int, default=0, help="random games for the draw rate")
    parser.add_argument("--players", type=int, help="override the number of players")
    parser.add_argument("--ranks", type=int, help="override the number of ranks")
    parser.add_argument("--suits", type=int, help="override the number of suits")
    parser.add_argument("--hand", type=int, help="override the hand size")
    parser.add_argument("--write", type=Path, help="also write the table to this markdown file")
    args = parser.parse_args()
    names = {
        "players": "num_players",
        "ranks": "num_ranks",
        "suits": "num_suits",
        "hand": "hand_size",
    }
    overrides = {key: getattr(args, arg) for arg, key in names.items() if getattr(args, arg)}
    rows = []
    for name in args.configs:
        caps = args.caps or [get_config(name).max_turns + e for e in args.cap_extra]
        for cap in caps:
            row = measure(name, cap, args.infoset_limit, args.draws, overrides)
            rows.append(row)
            print(markdown([row], args.infoset_limit).splitlines()[2], flush=True)
    table = markdown(rows, args.infoset_limit)
    print("\n" + table)
    if args.write:
        args.write.write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
