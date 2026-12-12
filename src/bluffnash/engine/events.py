"""Public events: everything all players see happen, in order.

The public history is what makes two states look the same or different to a player, so it must
never contain face-down card identities. Only a challenge reveals cards (``RevealEvent``).
"""

from dataclasses import dataclass

from bluffnash.engine.cards import Counts


@dataclass(frozen=True, slots=True)
class PlayEvent:
    player: int
    count: int
    claim: int


@dataclass(frozen=True, slots=True)
class ChallengeEvent:
    player: int


@dataclass(frozen=True, slots=True)
class DeclineEvent:
    player: int


@dataclass(frozen=True, slots=True)
class PassEvent:
    player: int


@dataclass(frozen=True, slots=True)
class RevealEvent:
    """The challenged cards are flipped face up; ``taker`` picks up the whole pile."""

    claimer: int
    challenger: int
    cards: Counts
    was_lie: bool
    taker: int


@dataclass(frozen=True, slots=True)
class SetAsideEvent:
    """same_rank mode: everyone else passed, the pile leaves play face down."""

    count: int
    next_leader: int


PublicEvent = PlayEvent | ChallengeEvent | DeclineEvent | PassEvent | RevealEvent | SetAsideEvent
