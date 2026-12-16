"""The tracker, fed one seat's view of a simulated game, rebuilds exactly what the engine shows
that seat (``observe``) after every move: same table, same hand, same hand log."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bluffnash.advisor.tracker import (
    Call,
    Input,
    MyPlay,
    Pass,
    TheirPlay,
    Tracker,
    apply,
    new_tracker,
)
from bluffnash.engine import cards as C
from bluffnash.engine.actions import Action, Challenge, Play
from bluffnash.engine.house.bots import RandomBot, ThumbBot
from bluffnash.engine.house.observation import observe
from bluffnash.engine.house.play import play_game, replay_states
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.house.state import HouseState


def entry_for(tracker: Tracker, before: HouseState, after: HouseState, action: Action) -> Input:
    """What the user would type for ``action``, knowing only what they can see."""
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


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.integers(2, 7),
    st.integers(0, 2**32 - 1),
    st.sampled_from(["random", "thumb"]),
    st.data(),
)
def test_tracker_matches_the_engine_view(
    players: int, seed: int, kind: str, data: st.DataObject
) -> None:
    config = HouseRules(num_players=players, num_ranks=6, num_suits=4, max_turns=600)
    agents = [RandomBot() if kind == "random" else ThumbBot()] * players
    result = play_game(config, agents, np.random.default_rng(seed))
    states = list(replay_states(result.log))
    me = data.draw(st.integers(0, players - 1))

    tracker = new_tracker(config, me, result.log.first_player, states[0].hands[me])
    assert tracker.observation() == observe(states[0], me)
    for before, after, action in zip(states, states[1:], result.log.actions, strict=False):
        tracker = apply(tracker, entry_for(tracker, before, after, action))
        assert tracker.observation() == observe(after, me)
