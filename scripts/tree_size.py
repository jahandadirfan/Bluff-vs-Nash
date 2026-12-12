"""Measure MiniBluff game-tree sizes, to decide which configs full-tree CFR can solve on a laptop.

Usage:
    uv run python scripts/tree_size.py                       # mini6/8/10 at cap and cap+4
    uv run python scripts/tree_size.py --configs mini6 --cap-extra 0
    uv run python scripts/tree_size.py --write reports/tree_sizes.md

Counts, per config and turn cap:
  deals        distinct deals (chance outcomes)
  histories    decision nodes (paths from the root), by player, and terminal nodes. Counted with
               memoisation: states that differ only in their history have identical subtrees, so
               each distinct position is expanded once and counts are summed.
  infosets     perfect-recall information sets per player and their (infoset, action) pairs, i.e.
               the size of CFR's regret and strategy tables. Needs every history enumerated, so it
               runs only below --infoset-limit decision nodes.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from bluffnash.engine.config import get_config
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
    seconds: float


def measure(name: str, max_turns: int, infoset_limit: int) -> Sizes:
    config = get_config(name, max_turns=max_turns)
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
        seconds=time.perf_counter() - start,
    )


def fmt(x: int | None) -> str:
    return "—" if x is None else f"{x:,}"


def markdown(rows: list[Sizes], infoset_limit: int) -> str:
    lines = [
        "| Config | Cap | Deals | Decision nodes (p0 / p1) | Terminal nodes | Info sets (p0 / p1) "
        "| Infoset-action pairs | Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dec = " / ".join(fmt(d) for d in r.decisions)
        inf = " / ".join(fmt(i) for i in r.infosets) if r.infosets else "—"
        lines.append(
            f"| {r.name} | {r.max_turns} | {fmt(r.deals)} | {dec} | {fmt(r.terminals)} | {inf} "
            f"| {fmt(r.infoset_actions)} | {r.seconds:.1f}s |"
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
    parser.add_argument("--write", type=Path, help="also write the table to this markdown file")
    args = parser.parse_args()
    rows = []
    for name in args.configs:
        caps = args.caps or [get_config(name).max_turns + e for e in args.cap_extra]
        for cap in caps:
            row = measure(name, cap, args.infoset_limit)
            rows.append(row)
            print(markdown([row], args.infoset_limit).splitlines()[2], flush=True)
    table = markdown(rows, args.infoset_limit)
    print("\n" + table)
    if args.write:
        args.write.write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
