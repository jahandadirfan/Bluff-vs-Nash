"""Public events the house rules add to the shared ones in ``bluffnash.engine.events``."""

from dataclasses import dataclass

from bluffnash.engine.events import (
    ChallengeEvent,
    PassEvent,
    PlayEvent,
    RevealEvent,
    SetAsideEvent,
)


@dataclass(frozen=True, slots=True)
class FinishEvent:
    """``player``'s last play can no longer be called: they finish in ``place`` (1 = first)."""

    player: int
    place: int


HouseEvent = PlayEvent | ChallengeEvent | PassEvent | RevealEvent | SetAsideEvent | FinishEvent
