"""An LLM as a Bluff player: prompt, ask, check, retry with feedback, and record everything.

Each decision sends the rules (system prompt) and the decision prompt. A reply that doesn't name
exactly one legal move gets the parser's error message back as a new user turn, up to
``max_retries`` times. If every attempt fails, the player makes a seeded random legal move and the
decision is recorded as invalid: the game goes on, and the invalid rate is measured instead of
hidden (spec success criterion 3: under 2% after retries).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from bluffnash.engine.actions import Action
from bluffnash.engine.observation import Observation
from bluffnash.llm.backend import Message, Usage
from bluffnash.llm.client import LLMClient
from bluffnash.llm.parse import ChoiceError, parse_choice
from bluffnash.llm.prompt import decision_prompt, rules_prompt

Failure = Literal["parse", "refusal", "truncated", "stopped"]
"""Why an attempt gave no move: unparseable reply (retried with feedback), the model refused,
the reply hit ``max_tokens``, or another stop reason. Only ``parse`` failures are retried: the
others would just repeat, and folding them into "formatting errors" would hide them."""
NO_RETRY_STOPS: dict[str, Failure] = {"refusal": "refusal", "max_tokens": "truncated"}


@dataclass(frozen=True)
class Attempt:
    reply: str
    stop_reason: str
    model: str
    """The model that actually answered (the API's resolved model name)."""
    cached: bool
    usage: Usage
    failure: Failure | None
    error: str | None
    """Parser message if the reply was rejected, else None."""


@dataclass(frozen=True)
class DecisionTrace:
    player: int
    turn: int
    sample: int
    num_options: int
    attempts: tuple[Attempt, ...]
    choice: int | None
    """1-based option the model chose; None if every attempt failed."""
    action: Action
    """The move made: the model's, or the random fallback."""

    @property
    def valid(self) -> bool:
        return self.choice is not None

    @property
    def failure(self) -> Failure | None:
        """Why the decision fell back to a random move (the last attempt's failure)."""
        return None if self.valid else self.attempts[-1].failure

    @property
    def retries(self) -> int:
        return len(self.attempts) - 1


@dataclass
class LLMPlayer:
    client: LLMClient
    max_retries: int = 2
    first_sample: int = 0
    """Sample index of a prompt's first occurrence. Each later occurrence of the same prompt in
    this player's games uses the next index, so a repeated situation is a fresh draw from the
    model rather than a cached copy of the first answer (the cache key includes the index), and a
    rerun replays the same sequence."""
    traces: list[DecisionTrace] = field(default_factory=list)
    _occurrences: Counter[str] = field(default_factory=Counter, repr=False)

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        system = rules_prompt(obs.config)
        prompt = decision_prompt(obs, legal)
        sample = self.first_sample + self._occurrences[prompt]
        self._occurrences[prompt] += 1
        messages: list[Message] = [("user", prompt)]
        attempts: list[Attempt] = []
        choice: int | None = None
        for _ in range(self.max_retries + 1):
            completion, cached = self.client.complete(system, messages, sample)
            failure, error = _judge(completion.text, completion.stop_reason, len(legal))
            if failure is None:
                choice = parse_choice(completion.text, len(legal))
            attempts.append(
                Attempt(
                    completion.text,
                    completion.stop_reason,
                    completion.model,
                    cached,
                    completion.usage,
                    failure,
                    error,
                )
            )
            if failure != "parse":
                break
            shown = completion.text or "(empty reply)"  # the API rejects empty assistant turns
            messages += [("assistant", shown), ("user", f"{error} Try again.")]
        action = legal[choice - 1] if choice is not None else legal[int(rng.integers(len(legal)))]
        self.traces.append(
            DecisionTrace(obs.player, obs.turn, sample, len(legal), tuple(attempts), choice, action)
        )
        return action


def _judge(text: str, stop_reason: str, num_options: int) -> tuple[Failure | None, str | None]:
    if stop_reason in NO_RETRY_STOPS:
        return NO_RETRY_STOPS[stop_reason], f"stop_reason={stop_reason}"
    if stop_reason != "end_turn":
        return "stopped", f"stop_reason={stop_reason}"
    try:
        parse_choice(text, num_options)
    except ChoiceError as err:
        return "parse", str(err)
    return None, None
