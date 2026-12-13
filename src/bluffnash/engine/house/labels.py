"""Ground-truth labels for every house-rules decision (analysis only, never shown to players).

Computed from the full state before the action. At every turn where a call was possible, the
labels say whether the callable play was a lie and whether the decider's own hand proved it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from bluffnash.engine.actions import Action, Challenge, Pass, Play
from bluffnash.engine.cards import Counts, total
from bluffnash.engine.house.state import HouseState, legal_actions


@dataclass(frozen=True, slots=True)
class HouseDecision:
    turn: int
    player: int
    action: Action
    hand: Counts
    hand_sizes: tuple[int, ...]
    pile_size: int
    leading: bool
    called: bool
    is_lie: bool | None
    """Plays only: at least one card is not the claimed rank."""
    forced: bool | None
    """Plays only: no truthful play existed and passing was not allowed."""
    claim_was_lie: bool | None
    """Turns where a call was legal: the callable play was a lie."""
    certain_lie: bool | None
    """Turns where a call was legal: the decider's own cards prove that play false."""


def label_decision(
    state: HouseState, action: Action, legal: Sequence[Action] | None = None
) -> HouseDecision:
    moves = legal_actions(state) if legal is None else legal
    p = state.current_player
    hand = state.hands[p]
    could_call = any(isinstance(a, Challenge) for a in moves)
    last = state.last
    claim_was_lie = certain = None
    if could_call and last is not None:
        claim_was_lie = last.play.is_lie
        certain = hand[last.play.claim] + last.play.size > state.config.num_suits
    honest = any(isinstance(a, Pass) or (isinstance(a, Play) and not a.is_lie) for a in moves)
    is_play = isinstance(action, Play)
    return HouseDecision(
        turn=state.turn,
        player=p,
        action=action,
        hand=hand,
        hand_sizes=state.hand_sizes,
        pile_size=total(state.pile),
        leading=state.round_rank is None,
        called=isinstance(action, Challenge),
        is_lie=action.is_lie if isinstance(action, Play) else None,
        forced=(not honest) if is_play else None,
        claim_was_lie=claim_was_lie,
        certain_lie=certain,
    )
