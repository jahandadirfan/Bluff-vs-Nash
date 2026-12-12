"""Running games: the agent interface and the game loop that records every decision."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from bluffnash.engine.actions import Action
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.labels import DecisionRecord, label_decision
from bluffnash.engine.log import GameLog
from bluffnash.engine.observation import Observation, observe
from bluffnash.engine.state import (
    GameState,
    IllegalActionError,
    apply,
    is_legal,
    legal_actions,
    new_random_game,
)


class Agent(Protocol):
    """Anything that picks an action from what one player can see."""

    def act(
        self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator
    ) -> Action: ...


class RandomAgent:
    """Uniform over legal actions. Baseline opponent and the engine's fuzzer."""

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        return legal[int(rng.integers(len(legal)))]


@dataclass(frozen=True, slots=True)
class GameResult:
    log: GameLog
    records: tuple[DecisionRecord, ...]
    final_state: GameState

    @property
    def returns(self) -> tuple[float, ...]:
        return self.final_state.returns()


def play_game(
    config: RulesConfig,
    agents: Sequence[Agent],
    rng: np.random.Generator,
    *,
    initial_state: GameState | None = None,
) -> GameResult:
    """Play one game. Deals from ``rng`` unless ``initial_state`` is given.

    The deal and every agent's choices share ``rng``, so changing an agent changes which deal comes
    next. For duplicate-deal evaluation, build the deal separately and pass ``initial_state``.
    """
    if len(agents) != config.num_players:
        raise ValueError(f"need {config.num_players} agents, got {len(agents)}")
    if initial_state is not None and (
        initial_state.config != config or initial_state.turn != 0 or initial_state.history
    ):
        raise ValueError("initial_state must be a fresh deal with the same config")
    state = initial_state if initial_state is not None else new_random_game(config, rng)
    start = state
    actions: list[Action] = []
    records: list[DecisionRecord] = []
    while not state.is_terminal:
        legal = legal_actions(state)
        player = state.current_player
        action = agents[player].act(observe(state, player), legal, rng)
        if not is_legal(state, action):
            raise IllegalActionError(f"agent {player} chose illegal action {action}")
        records.append(label_decision(state, action, legal))
        state = apply(state, action)
        actions.append(action)
    log = GameLog(config, start.hands, start.dead, start.current_player, tuple(actions))
    return GameResult(log=log, records=tuple(records), final_state=state)
