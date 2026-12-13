"""Simple house-rules bots: a random fuzzer and a rule-of-thumb player for playtests.

``ThumbBot`` is not a strategy anyone should copy; it plays plausibly enough that bot-vs-bot games
have realistic lengths (random play calls and passes far too erratically).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bluffnash.engine.actions import PASS, Action, Challenge, Play
from bluffnash.engine.house.observation import HouseObservation


class RandomBot:
    def act(
        self, obs: HouseObservation, legal: Sequence[Action], rng: np.random.Generator
    ) -> Action:
        return legal[int(rng.integers(len(legal)))]


@dataclass(frozen=True)
class ThumbBot:
    bluff_rate: float = 0.25
    """Chance of adding a bluff when holding none of the round's rank."""
    call_rate: float = 0.3
    """Chance of calling a play that isn't provably false; certain lies are always called."""

    def act(
        self, obs: HouseObservation, legal: Sequence[Action], rng: np.random.Generator
    ) -> Action:
        plays = [a for a in legal if isinstance(a, Play)]
        truthful = [a for a in plays if not a.is_lie]
        if obs.round_rank is None:
            if truthful:
                return max(truthful, key=lambda a: (a.size, -a.claim))
            return plays[int(rng.integers(len(plays)))] if plays else PASS
        last = obs.last
        if last is not None and any(isinstance(a, Challenge) for a in legal):
            held = obs.hand[last.claim]
            if held + last.count > obs.config.num_suits or rng.random() < self.call_rate:
                return Challenge()
        if truthful:
            return max(truthful, key=lambda a: a.size)
        small_bluffs = [a for a in plays if a.size == 1]
        if small_bluffs and rng.random() < self.bluff_rate:
            return small_bluffs[int(rng.integers(len(small_bluffs)))]
        return PASS
