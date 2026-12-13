"""Play a solved strategy (``PolicyTable``) from observations, like any other player.

The observation is turned back into the exact information-state key CFR used
(``information_state_from_observation``), so the CFR player sees nothing an LLM doesn't.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from bluffnash.engine.actions import Action
from bluffnash.engine.infoset import information_state_from_observation
from bluffnash.engine.observation import Observation
from bluffnash.solvers.policy import PolicyTable
from bluffnash.spiel.minibluff import ActionCodec


@dataclass(frozen=True)
class PolicyPlayer:
    table: PolicyTable

    @cached_property
    def codec(self) -> ActionCodec:
        return ActionCodec(self.table.config)

    def action_distribution(self, obs: Observation) -> dict[Action, float]:
        key = information_state_from_observation(obs)
        if key not in self.table:
            raise KeyError(f"information state not in the policy table: {key!r}")
        return {self.codec.decode(a): p for a, p in self.table.action_probs(key).items()}

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        if obs.config != self.table.config:
            raise ValueError("observation and policy table use different rules")
        dist = self.action_distribution(obs)
        if set(dist) != set(legal):
            raise ValueError("policy table actions do not match the legal moves")
        actions = list(legal)
        probs = np.array([dist[a] for a in actions])
        return actions[int(rng.choice(len(actions), p=probs / probs.sum()))]
