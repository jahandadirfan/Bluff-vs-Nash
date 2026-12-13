"""Solve a two-player MiniBluff game with array CFR+ and save the average strategy.

    uv run python scripts/solve_cfr.py --config mini6 --max-turns 8 --iterations 2000

Writes results/cfr/<name>/policy.npz (the strategy table), curve.csv (exploitability by iteration)
and run.json (settings, timings, provenance). CFR+ is deterministic, so there is no seed.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from bluffnash.engine.config import get_config
from bluffnash.provenance import engine_fingerprint, provenance
from bluffnash.solvers.best_response import exploitability, game_value
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import GameTree, build_tree


def load_or_build(name: str, max_turns: int, cache: Path) -> tuple[GameTree, float]:
    path = cache / f"tree_{name}_cap{max_turns}.npz"
    start = time.perf_counter()
    config = get_config(name, max_turns=max_turns)
    tree = GameTree.load(path) if path.exists() else None
    if tree is not None and (tree.config != config or tree.engine_hash != engine_fingerprint()):
        print(f"cached tree {path} is stale (rules or engine changed); rebuilding")
        tree = None
    if tree is None:
        tree = build_tree(config)
        cache.mkdir(parents=True, exist_ok=True)
        tree.save(path)
    return tree, time.perf_counter() - start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="mini6")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--target", type=float, default=0.0, help="stop once exploitability < target")
    ap.add_argument("--out", type=Path, default=Path("results/cfr"))
    args = ap.parse_args()
    if args.iterations < 1 or args.eval_every < 1:
        ap.error("--iterations and --eval-every must be at least 1")

    run_name = f"{args.config}_cap{args.max_turns}"
    out = args.out / run_name
    out.mkdir(parents=True, exist_ok=True)
    tree, build_s = load_or_build(args.config, args.max_turns, args.out / "trees")
    print(
        f"{run_name}: {tree.num_nodes:,} nodes, {tree.num_infosets:,} infosets, "
        f"{tree.num_pairs:,} pairs, depth {tree.num_levels - 1} (tree {build_s:.1f}s)"
    )

    solver = CFRPlus(tree)
    curve: list[dict[str, float]] = []
    solve_start = time.perf_counter()
    expl = float("inf")
    while solver.iterations < args.iterations:
        step = min(args.eval_every, args.iterations - solver.iterations)
        solver.iterate(step)
        avg = solver.average_policy()
        expl = exploitability(tree, avg)
        elapsed = time.perf_counter() - solve_start
        curve.append({"iteration": solver.iterations, "exploitability": expl, "seconds": elapsed})
        print(f"  iter {solver.iterations:>6}  exploitability {expl:.6f}  ({elapsed:.0f}s)")
        if expl < args.target:
            break

    avg = solver.average_policy()
    value = game_value(tree, avg)
    run = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "config": tree.config.model_dump(),
        "iterations": solver.iterations,
        "exploitability": expl,
        "game_value_p0": value,
        "tree": {
            "nodes": tree.num_nodes,
            "infosets": tree.num_infosets,
            "pairs": tree.num_pairs,
            "build_or_load_seconds": build_s,
        },
        "solve_seconds": time.perf_counter() - solve_start,
        "provenance": provenance(),
    }
    PolicyTable.from_tree(tree, avg, meta=run).save(out / "policy.npz")
    with (out / "curve.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["iteration", "exploitability", "seconds"])
        writer.writeheader()
        writer.writerows(curve)
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(f"done: exploitability {expl:.6f}, P0 value {value:+.4f} -> {out}")


if __name__ == "__main__":
    main()
