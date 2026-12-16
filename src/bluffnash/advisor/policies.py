"""The players inside the recommender's rollouts, and the moves it scores (D32).

``ProfileBot`` plays a friend exactly as their ``PlayModel`` says, the same habits the card counting
assumes. ``SafeBot`` plays the Nash end of the dial until the blueprint (A2) exists: call only
near-certain lies, play every true card it can, and bluff small at a fixed rate when stuck.

Rollout players read only their own hand and the public table, never the other hands.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bluffnash.advisor.belief import PlayModel
from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Action, Challenge, Play
from bluffnash.engine.house import table as T
from bluffnash.engine.house.observation import HouseObservation

SAFE_CALL_AT = 0.9
"""The safe heuristic calls only when the bluff chance is at least this."""
SAFE_BLUFF_RATE = 0.2
"""How often the safe heuristic bluffs one card when it can't follow honestly."""


def table_of(obs: HouseObservation) -> T.Table:
    """The public table, rebuilt from one seat's observation."""
    return T.Table(
        config=obs.config,
        hand_sizes=obs.hand_sizes,
        pile_size=obs.pile_size,
        discard_size=obs.discard_size,
        current_player=obs.current_player,
        round_rank=obs.round_rank,
        last=obs.last,
        finished=obs.finished,
        turn=obs.turn,
        history=obs.history,
    )


# --- building plays ----------------------------------------------------------------------------


def n_of(rank: int, k: int, num_ranks: int) -> C.Counts:
    return C.from_ranks([rank] * k, num_ranks)


def junk(hand: C.Counts, avoid: int, k: int) -> C.Counts | None:
    """``k`` cards to bluff with, never of rank ``avoid``: the loneliest ranks first, since those
    are the hardest to play honestly later. None if the hand hasn't enough other cards."""
    order = sorted((r for r in range(len(hand)) if r != avoid and hand[r]), key=lambda r: hand[r])
    picked: list[int] = []
    for r in order:
        picked += [r] * min(hand[r], k - len(picked))
    return C.from_ranks(picked, len(hand)) if len(picked) == k else None


def bluff(hand: C.Counts, claim: int, k: int) -> Play | None:
    """A ``k``-card play claiming ``claim`` with at least one false card: as many true cards as
    possible, the rest junk."""
    true = min(hand[claim], k - 1)
    rest = junk(hand, claim, k - true)
    return None if rest is None else Play(C.add(n_of(claim, true, len(hand)), rest), claim)


def best_rank(hand: C.Counts) -> int:
    """The rank you hold most of (the lowest such rank on ties)."""
    return max(range(len(hand)), key=lambda r: (hand[r], -r))


# --- the moves the recommender scores ------------------------------------------------------------


def candidates(hand: C.Counts, t: T.Table) -> list[Action]:
    """A short list of sensible moves: call, pass, every honest play, and one bluff per size
    (claiming the round's rank, or when leading the rank you hold most of)."""
    moves: list[Action] = []
    if T.can_call(t):
        moves.append(Challenge())
    if T.can_pass(t):
        moves.append(PASS)
    sizes = T.play_sizes(t)
    claims = T.claimable(t)
    for claim in claims:
        moves += [Play(n_of(claim, k, len(hand)), claim) for k in sizes if hand[claim] >= k]
    bluff_claim = t.round_rank if t.round_rank is not None else best_rank(hand)
    for k in sizes:
        play = bluff(hand, bluff_claim, k)
        if play is not None:
            moves.append(play)
    if not any(isinstance(m, Play) for m in moves) and len(sizes):
        moves.append(_any_play(hand, bluff_claim, sizes[0]))
    return list(dict.fromkeys(moves))


def _any_play(hand: C.Counts, claim: int, k: int) -> Play:
    """A forced play when nothing else fits (e.g. a short lead of only true cards)."""
    ranks = sorted(C.to_ranks(hand), key=lambda r: (r != claim, r))[:k]
    return Play(C.from_ranks(ranks, len(hand)), claim)


# --- the safe heuristic (the dial's Nash end for now) ------------------------------------------


def safe_mix(hand: C.Counts, t: T.Table, p_lie: float | None) -> dict[Action, float]:
    """The safe heuristic's move probabilities. ``p_lie`` is the bluff chance of the play you
    could call (None if there is none)."""
    if T.can_call(t) and p_lie is not None and p_lie >= SAFE_CALL_AT:
        return {Challenge(): 1.0}
    sizes = T.play_sizes(t)
    if not len(sizes):
        return {PASS: 1.0}
    if t.round_rank is None:
        rank = best_rank(hand)
        if hand[rank] >= sizes[0]:
            return {Play(n_of(rank, min(hand[rank], sizes[-1]), len(hand)), rank): 1.0}
        play = bluff(hand, rank, sizes[0]) or _any_play(hand, rank, sizes[0])
        return {play: 1.0}
    rank = t.round_rank
    if hand[rank] >= sizes[0]:
        return {Play(n_of(rank, min(hand[rank], sizes[-1]), len(hand)), rank): 1.0}
    play = bluff(hand, rank, sizes[0]) or _any_play(hand, rank, sizes[0])
    if not T.can_pass(t):
        return {play: 1.0}
    return {play: SAFE_BLUFF_RATE, PASS: 1.0 - SAFE_BLUFF_RATE}


def certain_lie(hand: C.Counts, t: T.Table) -> bool:
    """Counting your own cards proves the callable play false."""
    last = t.last
    return last is not None and hand[last.claim] + last.count > t.config.num_suits


def _sample(mix: dict[Action, float], rng: np.random.Generator) -> Action:
    actions = list(mix)
    if len(actions) == 1:
        return actions[0]
    return actions[int(rng.choice(len(actions), p=list(mix.values())))]


# --- rollout players -----------------------------------------------------------------------------


class RolloutPlayer:
    """A player that decides from its own hand and the public table only. Also a ``HouseAgent``."""

    def decide(self, hand: C.Counts, t: T.Table, rng: np.random.Generator) -> Action:
        raise NotImplementedError

    def act(
        self, obs: HouseObservation, legal: Sequence[Action], rng: np.random.Generator
    ) -> Action:
        return self.decide(obs.hand, table_of(obs), rng)


@dataclass(frozen=True)
class SafeBot(RolloutPlayer):
    """Plays ``safe_mix``, with the bluff chance from counting its own cards only."""

    def decide(self, hand: C.Counts, t: T.Table, rng: np.random.Generator) -> Action:
        p_lie = 1.0 if certain_lie(hand, t) else 0.0
        return _sample(safe_mix(hand, t, p_lie), rng)


@dataclass(frozen=True)
class ProfileBot(RolloutPlayer):
    """Plays exactly as ``PlayModel`` assumes: pick a legal size at random, then play honestly,
    bluff or pass by the habits. Calls at ``call_rate`` whatever the hand (None: the model's)."""

    model: PlayModel
    call_rate: float | None = None

    def decide(self, hand: C.Counts, t: T.Table, rng: np.random.Generator) -> Action:
        rate = self.model.call_rate if self.call_rate is None else self.call_rate
        if T.can_call(t) and rng.random() < rate:
            return Challenge()
        sizes = T.play_sizes(t)
        if not len(sizes):
            return PASS
        k = int(rng.choice(np.array(sizes)))
        r = len(hand)
        if t.round_rank is None:
            options = [rank for rank in range(r) if hand[rank] >= k]
            if options and rng.random() >= self.model.able_bluff:
                claim = int(rng.choice(options))
                return Play(n_of(claim, k, r), claim)
            return Play(_random_draw(hand, k, rng), int(rng.integers(r)))
        claim = t.round_rank
        can_pass = T.can_pass(t)
        if hand[claim] >= k:
            if can_pass and rng.random() < self.model.able_pass:
                return PASS
            if rng.random() >= self.model.able_bluff:
                return Play(n_of(claim, k, r), claim)
            return Play(_random_draw(hand, k, rng), claim)
        if rng.random() < self.model.stuck_bluff or not can_pass:
            return Play(_random_draw(hand, k, rng), claim)
        return PASS


def _random_draw(hand: C.Counts, k: int, rng: np.random.Generator) -> C.Counts:
    ranks = rng.permutation(C.to_ranks(hand))[:k]
    return C.from_ranks([int(x) for x in ranks], len(hand))
