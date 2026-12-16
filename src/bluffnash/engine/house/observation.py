"""What one player can see at the table. The only thing bots, the app and prompts may read.

Built field by field from public state plus the viewer's own hand, so other hands, the face-down
stack and the set-aside cards cannot leak in by accident.
"""

from dataclasses import dataclass

from bluffnash.engine.cards import Counts
from bluffnash.engine.house.events import HouseEvent
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.house.state import HouseState
from bluffnash.engine.house.table import PublicPlay
from bluffnash.engine.state import HandChange

__all__ = ["HouseObservation", "PublicPlay", "observe"]


@dataclass(frozen=True, slots=True)
class HouseObservation:
    player: int
    config: HouseRules
    current_player: int
    hand: Counts
    hand_sizes: tuple[int, ...]
    pile_size: int
    discard_size: int
    round_rank: int | None
    last: PublicPlay | None
    finished: tuple[int, ...]
    turn: int
    history: tuple[HouseEvent, ...]
    hand_log: tuple[HandChange, ...]
    """This player's own hand after each change (perfect recall)."""


def observe(state: HouseState, player: int) -> HouseObservation:
    if not 0 <= player < state.config.num_players:
        raise ValueError(f"player {player} out of range for {state.config.num_players} players")
    t = state.table
    return HouseObservation(
        player=player,
        config=t.config,
        current_player=t.current_player,
        hand=state.hands[player],
        hand_sizes=t.hand_sizes,
        pile_size=t.pile_size,
        discard_size=t.discard_size,
        round_rank=t.round_rank,
        last=t.last,
        finished=t.finished,
        turn=t.turn,
        history=t.history,
        hand_log=state.hand_log[player],
    )
