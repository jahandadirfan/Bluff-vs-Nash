"""Cards as rank-count vectors.

Suits never matter in Bluff, so a hand, the pile or a play is a tuple of counts indexed by rank
(0 = Ace): in mini8, ``(2, 1, 0, 0)`` is "A A 2". States that differ only in suits become identical,
which also shrinks the game tree CFR has to solve.
"""

from collections.abc import Iterator, Sequence
from itertools import combinations_with_replacement

Counts = tuple[int, ...]

RANK_NAMES: tuple[str, ...] = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")


def rank_name(rank: int) -> str:
    return RANK_NAMES[rank]


def zeros(num_ranks: int) -> Counts:
    return (0,) * num_ranks


def total(counts: Counts) -> int:
    return sum(counts)


def add(a: Counts, b: Counts) -> Counts:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def sub(a: Counts, b: Counts) -> Counts:
    out = tuple(x - y for x, y in zip(a, b, strict=True))
    if any(v < 0 for v in out):
        raise ValueError(f"cannot remove {b} from {a}")
    return out


def contains(hand: Counts, cards: Counts) -> bool:
    return all(h >= c for h, c in zip(hand, cards, strict=True))


def from_ranks(ranks: Sequence[int], num_ranks: int) -> Counts:
    counts = [0] * num_ranks
    for r in ranks:
        counts[r] += 1
    return tuple(counts)


def to_ranks(counts: Counts) -> list[int]:
    return [r for r, n in enumerate(counts) for _ in range(n)]


def sub_multisets(hand: Counts, size: int) -> Iterator[Counts]:
    """Every distinct way to take ``size`` cards from ``hand``, in a fixed deterministic order.

    Uses ``itertools.combinations_with_replacement`` over the ranks held (C speed), then drops
    combinations that need more copies of a rank than the hand has.
    """
    present = [r for r, n in enumerate(hand) if n > 0]
    for combo in combinations_with_replacement(present, size):
        counts = [0] * len(hand)
        for r in combo:
            counts[r] += 1
        if all(counts[r] <= hand[r] for r in set(combo)):
            yield tuple(counts)


def format_counts(counts: Counts) -> str:
    return " ".join(rank_name(r) for r in to_ranks(counts)) or "-"
