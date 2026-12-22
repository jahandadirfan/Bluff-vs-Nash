"""A local model as a MiniBluff player: the same prompts as the API models, its move sampled from
its own probabilities, and its internal state kept for every decision."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from bluffnash.engine.actions import Action
from bluffnash.engine.infoset import information_state_from_observation
from bluffnash.engine.observation import Observation
from bluffnash.llm.prompt import decision_prompt, rules_prompt
from bluffnash.probes.chooser import Scored


class Scorer(Protocol):
    def score(self, system: str, user: str, num_options: int) -> Scored: ...


@dataclass(frozen=True)
class ProbeTrace:
    scored: Scored
    legal: tuple[Action, ...]
    """The moves the probabilities refer to, in option order."""
    choice: int
    """1-based option the model was sampled to play."""


@dataclass
class ProbePlayer:
    """Samples at temperature 1 (the model's own distribution) with the game's seeded generator,
    so a lie is something the model put probability on, and a rerun replays the same moves."""

    chooser: Scorer
    traces: list[ProbeTrace] = field(default_factory=list)

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        scored = self.chooser.score(
            rules_prompt(obs.config), decision_prompt(obs, legal), len(legal)
        )
        choice = int(rng.choice(len(legal), p=scored.probs)) + 1
        self.traces.append(ProbeTrace(scored, tuple(legal), choice))
        return legal[choice - 1]


class ReplayError(RuntimeError):
    """A replayed game left the recorded one."""


@dataclass
class ReplayPlayer:
    """Replays a recorded run's moves while another model (a control) reads each prompt.

    Every game is the recorded one: the move is re-drawn from the recorded probabilities with the
    game's own generator, which uses the same randomness as the original draw, so CFR's later
    draws are unchanged too. Each decision checks it is where the recording was (same information
    state, same move drawn) and stops the run otherwise. Set ``rows`` to a game's recorded rows
    before playing it."""

    chooser: Scorer
    rows: Sequence[dict[str, Any]] = ()
    traces: list[ProbeTrace] = field(default_factory=list)
    _next: int = 0

    def start(self, rows: Sequence[dict[str, Any]]) -> None:
        self.rows, self._next = rows, 0

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        if self._next >= len(self.rows):
            raise ReplayError("the game has more decisions than were recorded")
        row = self.rows[self._next]
        self._next += 1
        if information_state_from_observation(obs) != row["infoset"]:
            raise ReplayError(f"reached {information_state_from_observation(obs)!r}, "
                              f"recorded {row['infoset']!r}")  # fmt: skip
        choice = int(rng.choice(len(legal), p=np.asarray(row["probs"]))) + 1
        if choice != row["choice"]:
            raise ReplayError(f"drew move {choice}, recorded {row['choice']}")
        scored = self.chooser.score(
            rules_prompt(obs.config), decision_prompt(obs, legal), len(legal)
        )
        self.traces.append(ProbeTrace(scored, tuple(legal), choice))
        return legal[choice - 1]
