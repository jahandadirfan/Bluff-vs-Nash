"""What one player can see at the table. The only thing bots, the app and prompts may read.

Built field by field from public state plus the viewer's own hand, so other hands, the face-down
stack and the set-aside cards cannot leak in by accident.
"""

from dataclasses import dataclass

from bluffnash.engine.cards import Counts, total
from bluffnash.engine.house.events import HouseEvent
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.house.state import HouseState
from bluffnash.engine.state import HandChange


@dataclass(frozen=True, slots=True)
class PublicPlay:
    """The callable play as everyone sees it: who, how many cards, which rank. Not the cards."""

    player: int
    count: int
    claim: int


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
    last = state.last
    return HouseObservation(
        player=player,
        config=state.config,
        current_player=state.current_player,
        hand=state.hands[player],
        hand_sizes=state.hand_sizes,
        pile_size=total(state.pile),
        discard_size=total(state.discard),
        round_rank=state.round_rank,
        last=None if last is None else PublicPlay(last.player, last.play.size, last.play.claim),
        finished=state.finished,
        turn=state.turn,
        history=state.history,
        hand_log=state.hand_log[player],
    )
