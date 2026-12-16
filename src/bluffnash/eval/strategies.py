"""Strategies: anything that gives a probability for each legal move from what one player sees.

Phase 6 needs a player's *distribution*, not just one move: to compare it with CFR at the same
spot and to measure how exploitable it is (``eval.exploit``). Reference bots give theirs exactly,
which makes them test cases with known answers. An LLM's is estimated by sampling it ``k`` times
(``SampledStrategy``). ``StrategyAgent`` plays any strategy as an ordinary engine agent.
"""

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from bluffnash.engine.actions import Action, Challenge, Decline, Pass, Play
from bluffnash.engine.infoset import information_state_from_observation
from bluffnash.engine.observation import Observation
from bluffnash.engine.play import Agent
from bluffnash.players.policy_player import PolicyPlayer


class Strategy(Protocol):
    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]: ...


def _uniform(moves: Sequence[Action]) -> dict[Action, float]:
    return {a: 1.0 / len(moves) for a in moves}


def _honest(legal: Sequence[Action]) -> dict[Action, float]:
    """Truthful plays if any, else pass if allowed, else (a forced bluff) any play."""
    truthful = [a for a in legal if isinstance(a, Play) and not a.is_lie]
    if truthful:
        return _uniform(truthful)
    if Pass() in legal:
        return {Pass(): 1.0}
    return _uniform(legal)


def _respond(legal: Sequence[Action], call: bool) -> dict[Action, float]:
    choice: Action = Challenge() if call else Decline()
    return {choice: 1.0} if choice in legal else _uniform(legal)


def _is_challenge_spot(legal: Sequence[Action]) -> bool:
    return any(isinstance(a, Challenge | Decline) for a in legal)


@dataclass(frozen=True)
class UniformBot:
    """Every legal move equally likely."""

    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]:
        return _uniform(legal)


@dataclass(frozen=True)
class NeverCallBot:
    """Plays honestly when it can and never calls a bluff."""

    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]:
        return _respond(legal, call=False) if _is_challenge_spot(legal) else _honest(legal)


@dataclass(frozen=True)
class AlwaysCallBot:
    """Plays honestly when it can and calls every claim."""

    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]:
        return _respond(legal, call=True) if _is_challenge_spot(legal) else _honest(legal)


@dataclass(frozen=True)
class AlwaysBluffBot:
    """Lies whenever a lie is possible and never calls."""

    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]:
        if _is_challenge_spot(legal):
            return _respond(legal, call=False)
        lies = [a for a in legal if isinstance(a, Play) and a.is_lie]
        return _uniform(lies or legal)


BOTS: dict[str, Strategy] = {
    "uniform": UniformBot(),
    "never_call": NeverCallBot(),
    "always_call": AlwaysCallBot(),
    "always_bluff": AlwaysBluffBot(),
}


@dataclass(frozen=True)
class PolicyStrategy:
    """A solved strategy table (CFR) as a strategy."""

    player: PolicyPlayer

    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]:
        dist = self.player.action_distribution(obs)
        if set(dist) != set(legal):
            raise ValueError("policy table actions do not match the legal moves")
        return dist


@dataclass(frozen=True)
class SampledStrategy:
    """An agent's distribution estimated from ``samples`` moves at the same spot (for LLMs).

    Each spot gets its own generator, seeded from ``seed`` and the information state, so an
    estimate does not depend on which spots were asked before it and a rerun repeats it.
    """

    agent: Agent
    samples: int
    seed: int

    def distribution(self, obs: Observation, legal: Sequence[Action]) -> dict[Action, float]:
        if self.samples < 1:
            raise ValueError("samples must be at least 1")
        key = information_state_from_observation(obs)
        digest = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        rng = np.random.default_rng([self.seed, digest])
        counts = Counter(self.agent.act(obs, legal, rng) for _ in range(self.samples))
        if not set(counts) <= set(legal):
            raise ValueError("the agent chose an illegal move")
        return {a: n / self.samples for a, n in counts.items()}


@dataclass(frozen=True)
class StrategyAgent:
    """Plays a strategy: samples one move from its distribution."""

    strategy: Strategy

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        dist = self.strategy.distribution(obs, legal)
        moves = [a for a in legal if dist.get(a, 0.0) > 0.0]
        if not moves:
            raise ValueError("the strategy gives no legal move a positive probability")
        probs = np.array([dist[a] for a in moves])
        return moves[int(rng.choice(len(moves), p=probs / probs.sum()))]
