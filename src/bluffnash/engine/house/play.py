"""Running house-rules games: the bot interface, the game loop and replayable logs."""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from bluffnash.engine.actions import Action, action_from_dict, action_to_dict
from bluffnash.engine.cards import Counts
from bluffnash.engine.house.labels import HouseDecision, label_decision
from bluffnash.engine.house.observation import HouseObservation, observe
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.house.state import (
    HouseState,
    IllegalActionError,
    apply,
    is_legal,
    legal_actions,
    new_game,
    new_random_game,
)


class HouseAgent(Protocol):
    """Anything that picks an action from what one player can see."""

    def act(
        self, obs: HouseObservation, legal: Sequence[Action], rng: np.random.Generator
    ) -> Action: ...


@dataclass(frozen=True, slots=True)
class HouseLog:
    """Config, deal, starter and every action: enough to replay a game exactly."""

    config: HouseRules
    hands: tuple[Counts, ...]
    discard: Counts
    first_player: int
    actions: tuple[Action, ...]

    def to_json(self) -> str:
        data: dict[str, Any] = {
            "config": self.config.model_dump(),
            "hands": [list(h) for h in self.hands],
            "discard": list(self.discard),
            "first_player": self.first_player,
            "actions": [action_to_dict(a) for a in self.actions],
        }
        return json.dumps(data, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "HouseLog":
        data = json.loads(text)
        return cls(
            config=HouseRules.model_validate(data["config"]),
            hands=tuple(tuple(h) for h in data["hands"]),
            discard=tuple(data["discard"]),
            first_player=int(data["first_player"]),
            actions=tuple(action_from_dict(a) for a in data["actions"]),
        )


def replay_states(log: HouseLog) -> Iterator[HouseState]:
    state = new_game(log.config, log.hands, log.first_player, log.discard)
    yield state
    for action in log.actions:
        state = apply(state, action)
        yield state


@dataclass(frozen=True, slots=True)
class HouseResult:
    log: HouseLog
    records: tuple[HouseDecision, ...]
    final_state: HouseState

    @property
    def returns(self) -> tuple[float, ...]:
        return self.final_state.returns()


def play_game(
    config: HouseRules,
    agents: Sequence[HouseAgent],
    rng: np.random.Generator,
    *,
    initial_state: HouseState | None = None,
) -> HouseResult:
    """Play one game to the end. Deals from ``rng`` unless ``initial_state`` is given."""
    if len(agents) != config.num_players:
        raise ValueError(f"need {config.num_players} agents, got {len(agents)}")
    state = initial_state if initial_state is not None else new_random_game(config, rng)
    if state.config != config or state.turn != 0:
        raise ValueError("initial_state must be a fresh deal with the same config")
    start = state
    actions: list[Action] = []
    records: list[HouseDecision] = []
    while not state.is_terminal:
        legal = legal_actions(state)
        player = state.current_player
        action = agents[player].act(observe(state, player), legal, rng)
        if not is_legal(state, action):
            raise IllegalActionError(f"agent {player} chose illegal action {action}")
        records.append(label_decision(state, action, legal))
        state = apply(state, action)
        actions.append(action)
    log = HouseLog(config, start.hands, start.discard, start.current_player, tuple(actions))
    return HouseResult(log=log, records=tuple(records), final_state=state)
