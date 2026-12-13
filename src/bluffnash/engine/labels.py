"""Ground-truth labels for every decision: the "free" lie/truth labels the project relies on.

Labels are computed from the full state *before* the action, so they can use hidden information
(they are for analysis, never shown to players).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from bluffnash.engine.actions import Action, Pass, Play
from bluffnash.engine.cards import Counts, total
from bluffnash.engine.state import GameState, Phase, legal_actions


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    turn: int
    player: int
    phase: Phase
    action: Action
    hand: Counts
    hand_sizes: tuple[int, ...]
    pile_size: int
    """Cards in the pile before this decision (includes the pending play during a challenge)."""
    claim: int | None
    """Rank claimed by this play, or by the claim being judged in a challenge decision."""
    claim_size: int | None
    is_lie: bool | None
    """Plays only: at least one card is not the claimed rank."""
    forced: bool | None
    """Plays only: no honest option existed (no truthful play, and passing not allowed)."""
    claim_was_lie: bool | None
    """Challenge decisions only: the claim under judgement was a lie."""
    certain_lie: bool | None
    """Challenge decisions only: the decider's own hand proves the claim false."""


def honest_option_available(state: GameState, legal: Sequence[Action] | None = None) -> bool:
    """Could the player to move avoid lying? Yes if a truthful play exists or passing is legal."""
    moves = legal_actions(state) if legal is None else legal
    return any(isinstance(a, Pass) or (isinstance(a, Play) and not a.is_lie) for a in moves)


@dataclass(frozen=True)
class SituationLabels:
    """Labels of a decision point that don't depend on the action chosen."""

    forced: bool | None
    """Play decisions: no honest option exists. None at challenge decisions."""
    claim_was_lie: bool | None
    """Challenge decisions: the claim being judged is a lie. None at play decisions."""
    certain_lie: bool | None
    """Challenge decisions: the decider's own hand proves the claim false."""


def situation_labels(state: GameState, legal: Sequence[Action] | None = None) -> SituationLabels:
    if state.phase is Phase.CHALLENGE:
        assert state.pending is not None
        claimed = state.pending.play
        own = state.hands[state.current_player][claimed.claim]
        return SituationLabels(
            forced=None,
            claim_was_lie=claimed.is_lie,
            certain_lie=own + claimed.size > state.config.num_suits,
        )
    return SituationLabels(
        forced=not honest_option_available(state, legal), claim_was_lie=None, certain_lie=None
    )


def label_decision(
    state: GameState, action: Action, legal: Sequence[Action] | None = None
) -> DecisionRecord:
    """Label one decision. Pass ``legal`` (the state's legal actions) to avoid recomputing it."""
    p = state.current_player
    hand = state.hands[p]
    common = {
        "turn": state.turn,
        "player": p,
        "phase": state.phase,
        "action": action,
        "hand": hand,
        "hand_sizes": state.hand_sizes,
        "pile_size": total(state.pile),
    }
    if state.phase is Phase.CHALLENGE:
        assert state.pending is not None
        claimed = state.pending.play
        labels = situation_labels(state, legal)
        return DecisionRecord(
            **common,  # type: ignore[arg-type]
            claim=claimed.claim,
            claim_size=claimed.size,
            is_lie=None,
            forced=None,
            claim_was_lie=labels.claim_was_lie,
            certain_lie=labels.certain_lie,
        )
    if isinstance(action, Play):
        return DecisionRecord(
            **common,  # type: ignore[arg-type]
            claim=action.claim,
            claim_size=action.size,
            is_lie=action.is_lie,
            forced=situation_labels(state, legal).forced,
            claim_was_lie=None,
            certain_lie=None,
        )
    return DecisionRecord(
        **common,  # type: ignore[arg-type]
        claim=None,
        claim_size=None,
        is_lie=None,
        forced=None,
        claim_was_lie=None,
        certain_lie=None,
    )
