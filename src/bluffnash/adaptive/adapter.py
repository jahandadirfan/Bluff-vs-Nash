"""The adaptive exploiter: starts as CFR, learns the opponent, and leans on what it learned.

Loop: play a game -> ``learn`` from what it saw -> every so often ``replan``.

A replan refits the opponent model, turns it into a full strategy, and solves a restricted Nash
response against it for each seat. The response's ``weight`` (how much to trust the model) grows
with the evidence: ``max_weight x n / (n + half_confidence)``, n being the decayed number of
observations about the opponent in that seat. So a new opponent meets plain CFR, and a well-known
one gets exploited hard.

A guard caps the risk: after each solve the exploiter's exploitability in that seat (how much a
perfect opponent would gain over the equilibrium value) is computed exactly. Above
``max_exploitability`` the weight is halved and the response re-solved, up to ``guard_steps``
times; if it is still too risky, that seat plays CFR.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from bluffnash.adaptive.features import infoset_features
from bluffnash.adaptive.model import (
    ModelFitter,
    ModelSettings,
    Offsets,
    OpponentModel,
    observe_game,
)
from bluffnash.adaptive.rnr import RestrictedNashResponse, seat_values
from bluffnash.engine.actions import Action
from bluffnash.engine.infoset import information_state_from_observation
from bluffnash.engine.labels import DecisionRecord
from bluffnash.engine.observation import Observation
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.solvers.best_response import game_value
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import F64, GameTree


@dataclass(frozen=True)
class AdapterSettings:
    model: ModelSettings = field(default_factory=ModelSettings)
    max_weight: float = 0.8
    half_confidence: float = 100.0
    max_exploitability: float = 0.05
    first_iterations: int = 300
    warm_iterations: int = 60
    guard_steps: int = 3


@dataclass(frozen=True)
class SeatPlan:
    weight: float
    """Trust in the model actually used (0 = plain CFR)."""
    exploitability: float
    """How much a perfect opponent gains over the equilibrium value against this seat."""
    fallback: bool = False
    """The guard rejected every weight it tried, so this seat plays CFR."""
    rejected_gap: float = 0.0
    """With ``fallback``: the exploitability of the last response the guard rejected."""


@dataclass
class RecordingAgent:
    """Plays a strategy table and remembers its own (information state, move) at each decision:
    what the opponent model ties each sighting to."""

    player: PolicyPlayer
    moves: list[tuple[str, Action]] = field(default_factory=list)

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        action = self.player.act(obs, legal, rng)
        self.moves.append((information_state_from_observation(obs), action))
        return action


class AdaptiveExploiter:
    def __init__(self, tree: GameTree, nash: F64, settings: AdapterSettings) -> None:
        if not 0.0 <= settings.max_weight <= 1.0:
            raise ValueError("max_weight must be in [0, 1]")
        self.tree, self.nash, self.settings = tree, nash, settings
        self.model = OpponentModel(settings.model)
        self.fitter = ModelFitter(tree, nash, infoset_features(tree))
        self.offsets = Offsets.zero()
        self.model_sigma: F64 = nash.copy()
        self._solvers = (RestrictedNashResponse(tree, 0), RestrictedNashResponse(tree, 1))
        self._solved = [False, False]
        v0 = game_value(tree, nash)
        self._equilibrium = (v0, -v0)
        self.sigma: F64 = nash.copy()
        self._player = PolicyPlayer(PolicyTable.from_tree(tree, self.sigma))

    def agent(self) -> RecordingAgent:
        """A fresh agent for one game, playing the current strategy."""
        return RecordingAgent(self._player)

    def learn(self, records: Sequence[DecisionRecord], seat: int, agent: RecordingAgent) -> None:
        self.model = self.model.updated(observe_game(records, seat, agent.moves))

    def replan(self) -> tuple[SeatPlan, SeatPlan]:
        """Refit the model (weighting hidden histories by the previous model), then re-solve."""
        self.offsets = self.fitter.fit(self.model, reference=self.model_sigma)
        self.model_sigma = self.fitter.policy(self.offsets)
        model = self.model_sigma
        plans = tuple(self._plan_seat(seat, model) for seat in (0, 1))
        seat0, seat1 = plans[0][1], plans[1][1]
        self.sigma = np.where(self.tree.pair_player == 0, seat0, seat1)
        self._player = PolicyPlayer(PolicyTable.from_tree(self.tree, self.sigma))
        return plans[0][0], plans[1][0]

    def _plan_seat(self, seat: int, model: F64) -> tuple[SeatPlan, F64]:
        s = self.settings
        evidence = self.model.evidence(1 - seat)
        weight = s.max_weight * evidence / (evidence + s.half_confidence)
        if weight <= 0.0:
            return SeatPlan(0.0, 0.0), self.nash
        gap = 0.0
        for _ in range(s.guard_steps + 1):
            iterations = s.warm_iterations if self._solved[seat] else s.first_iterations
            sigma = self._solvers[seat].solve(model, weight, iterations)
            self._solved[seat] = True
            worst, _ = seat_values(self.tree, sigma, model, seat)
            gap = max(self._equilibrium[seat] - worst, 0.0)
            if gap <= s.max_exploitability:
                return SeatPlan(weight, gap), sigma
            weight /= 2.0
        return SeatPlan(0.0, 0.0, fallback=True, rejected_gap=gap), self.nash
