"""Game logs: config + deal + action list. Enough to replay any game exactly; serialises to JSON."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bluffnash.engine.actions import Action, action_from_dict, action_to_dict
from bluffnash.engine.cards import Counts
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.state import GameState, apply, new_game


@dataclass(frozen=True, slots=True)
class GameLog:
    config: RulesConfig
    hands: tuple[Counts, ...]
    dead: Counts
    first_player: int
    actions: tuple[Action, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.model_dump(),
            "hands": [list(h) for h in self.hands],
            "dead": list(self.dead),
            "first_player": self.first_player,
            "actions": [action_to_dict(a) for a in self.actions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameLog":
        return cls(
            config=RulesConfig.model_validate(data["config"]),
            hands=tuple(tuple(h) for h in data["hands"]),
            dead=tuple(data["dead"]),
            first_player=int(data["first_player"]),
            actions=tuple(action_from_dict(a) for a in data["actions"]),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "GameLog":
        return cls.from_dict(json.loads(text))


def replay_states(log: GameLog) -> Iterator[GameState]:
    """Every state of the game, from the deal to the end."""
    state = new_game(log.config, log.hands, log.dead, log.first_player)
    yield state
    for action in log.actions:
        state = apply(state, action)
        yield state


def replay(log: GameLog) -> GameState:
    """The final state of a logged game."""
    *_, final = replay_states(log)
    return final


def write_jsonl(path: Path, logs: Iterable[GameLog]) -> None:
    with path.open("w") as f:
        for log in logs:
            f.write(log.to_json() + "\n")


def read_jsonl(path: Path) -> Iterator[GameLog]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield GameLog.from_json(line)
