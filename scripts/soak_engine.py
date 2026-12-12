"""Soak test: play many random-vs-random games and check every invariant at every step.

Usage:
    uv run python scripts/soak_engine.py --games 100000 --configs mini6 mini8 mini10 full
    uv run python scripts/soak_engine.py --games 1000 --workers 1   # quick run

Exits non-zero and prints the seed of the first failing game, which replays it exactly.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bluffnash.engine.config import get_config
from bluffnash.engine.invariants import check_invariants
from bluffnash.engine.state import apply, legal_actions, new_random_game


def soak_chunk(config_name: str, seeds: range) -> tuple[Counter[str], list[str]]:
    cfg = get_config(config_name)
    stats: Counter[str] = Counter()
    failures: list[str] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        state = new_random_game(cfg, rng)
        try:
            check_invariants(state)
            while not state.is_terminal:
                moves = legal_actions(state)
                if not moves:
                    raise AssertionError("non-terminal state with no legal actions")
                state = apply(state, moves[int(rng.integers(len(moves)))])
                check_invariants(state)
                stats["decisions"] += 1
            if abs(sum(state.returns())) > 1e-9:
                raise AssertionError(f"returns not zero-sum: {state.returns()}")
        except AssertionError as err:
            failures.append(f"{config_name} seed={seed}: {err}")
            continue
        stats["games"] += 1
        stats["wins" if state.winner is not None else "draws"] += 1
        stats["turns"] += state.turn
    return stats, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=100_000)
    parser.add_argument("--configs", nargs="+", default=["mini6", "mini8", "mini10", "full"])
    parser.add_argument("--workers", type=int, default=None, help="default: all CPU cores")
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()

    ok = True
    for name in args.configs:
        start = time.perf_counter()
        chunk = max(1, args.games // 64)
        bounds = range(args.seed_offset, args.seed_offset + args.games, chunk)
        ranges = [range(b, min(b + chunk, args.seed_offset + args.games)) for b in bounds]
        total: Counter[str] = Counter()
        failures: list[str] = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for stats, fails in pool.map(soak_chunk, [name] * len(ranges), ranges):
                total.update(stats)
                failures.extend(fails)
        elapsed = time.perf_counter() - start
        games = total["games"]
        print(
            f"{name:7s} games={games:>7d} failures={len(failures)} "
            f"wins={total['wins'] / max(games, 1):.1%} draws={total['draws'] / max(games, 1):.1%} "
            f"mean_turns={total['turns'] / max(games, 1):.1f} "
            f"decisions={total['decisions']} time={elapsed:.1f}s"
        )
        for line in failures[:10]:
            print("  FAIL", line)
        ok = ok and not failures
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
