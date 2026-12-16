"""Following a game you can see in full (a simulation or the web game) from one seat's view.

``entry_for`` turns a move of the real game into exactly what that seat's player would type into
the tracker, using only what that seat can see. The tracker replay tests prove the result matches
the engine's ``observe`` after every move.
"""

from bluffnash.advisor.tracker import Call, Input, MyPlay, Pass, TheirPlay, Tracker
from bluffnash.engine import cards as C
from bluffnash.engine.actions import Action, Challenge, Play
from bluffnash.engine.house.state import HouseState


def entry_for(tracker: Tracker, before: HouseState, after: HouseState, action: Action) -> Input:
    """What the tracker's seat would enter for ``action``, knowing only what it can see."""
    me = tracker.me
    if isinstance(action, Play):
        if before.current_player == me:
            return MyPlay(action.cards, action.claim)
        return TheirPlay(action.size, action.claim)
    if not isinstance(action, Challenge):
        return Pass()
    assert before.last is not None
    revealed = before.last.play.cards
    if after.hands[me] == before.hands[me]:
        return Call(revealed=revealed)  # the stack went to someone else
    known = revealed
    for segment in tracker.stack[:-1]:
        if segment.cards is not None:
            known = C.add(known, segment.cards)
    pickup = C.sub(C.sub(after.hands[me], tracker.hand), known)
    return Call(revealed=revealed, pickup=pickup)
