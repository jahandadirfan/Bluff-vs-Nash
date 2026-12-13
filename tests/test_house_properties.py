"""Property tests for the house rules: invariants, no leaks and exact replay in every game.

Hypothesis draws rule sets (2-7 players, small to full decks) and seeds, plays whole games with
random and rule-of-thumb bots, and shrinks any failure to a minimal case.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bluffnash.engine import cards as C
from bluffnash.engine.actions import Action, Challenge, Pass, Play
from bluffnash.engine.house.bots import RandomBot, ThumbBot
from bluffnash.engine.house.invariants import check_invariants
from bluffnash.engine.house.observation import observe
from bluffnash.engine.house.play import HouseAgent, play_game, replay_states
from bluffnash.engine.house.rules import HouseRules, house_config
from bluffnash.engine.house.state import HouseState, LastPlay, is_legal, legal_actions

FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def rules(draw: st.DrawFn) -> HouseRules:
    players = draw(st.integers(2, 7))
    ranks = draw(st.integers(2, 13))
    suits = draw(st.integers(1, 4))
    lead_min = draw(st.integers(1, 3))
    add_min = draw(st.integers(1, 2))
    return HouseRules(
        num_players=players,
        num_ranks=ranks,
        num_suits=max(suits, -(-players // ranks)),  # enough cards for everyone
        lead_min=lead_min,
        lead_max=draw(st.integers(lead_min, lead_min + 2)),
        add_min=add_min,
        add_max=draw(st.integers(add_min, add_min + 3)),
        max_turns=draw(st.one_of(st.just(3000), st.integers(1, 400))),
    )


def bots(kind: str, n: int) -> Sequence[HouseAgent]:
    return [RandomBot() if kind == "random" else ThumbBot()] * n


def states_of(config: HouseRules, seed: int, kind: str) -> list[HouseState]:
    result = play_game(config, bots(kind, config.num_players), np.random.default_rng(seed))
    return list(replay_states(result.log))


@FAST
@given(rules(), st.integers(0, 2**32 - 1), st.sampled_from(["random", "thumb"]))
def test_invariants_hold_at_every_step(config: HouseRules, seed: int, kind: str) -> None:
    states = states_of(config, seed, kind)
    for state in states:
        check_invariants(state)
    assert states[-1].is_terminal
    places = states[-1].places()
    assert sum(places) == sum(range(1, config.num_players + 1))  # ties share, total unchanged
    assert abs(sum(states[-1].returns())) < 1e-9


@FAST
@given(rules(), st.integers(0, 2**32 - 1))
def test_is_legal_agrees_with_legal_actions(config: HouseRules, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for state in states_of(config, seed, "random")[:60]:
        legal = legal_actions(state)
        assert all(is_legal(state, a) for a in legal)
        if state.is_terminal:
            continue
        hand = state.hands[state.current_player]
        probes: list[Action] = [Challenge(), Pass()]
        for size in range(1, min(5, C.total(hand)) + 1):
            cards = next(C.sub_multisets(hand, size))
            probes += [Play(cards, int(rng.integers(config.num_ranks)))]
        for action in probes:
            assert is_legal(state, action) == (action in legal)


@FAST
@given(rules(), st.integers(0, 2**32 - 1))
def test_replaying_a_log_reproduces_the_game(config: HouseRules, seed: int) -> None:
    result = play_game(config, bots("thumb", config.num_players), np.random.default_rng(seed))
    from bluffnash.engine.house.play import HouseLog

    log = HouseLog.from_json(result.log.to_json())
    assert log == result.log
    assert list(replay_states(log))[-1] == result.final_state


def _shuffle_hidden(state: HouseState, viewer: int, rng: np.random.Generator) -> HouseState:
    """Deal every card the viewer can't see (other hands, the callable play's cards, the rest of
    the stack, set-aside cards) again at random, keeping every pile's size. The viewer's own last
    play stays: they know those cards."""
    others = [p for p in range(state.config.num_players) if p != viewer]
    last = state.last
    hide_last = last is not None and last.player != viewer
    last_cards = last.play.cards if hide_last and last is not None else C.zeros(len(state.pile))
    rest = C.sub(state.pile, last_cards)
    piles = [state.hands[p] for p in others] + [last_cards, rest, state.discard]
    hidden = np.array([r for counts in piles for r in C.to_ranks(counts)])
    rng.shuffle(hidden)
    new_piles, i = [], 0
    for counts in piles:
        k = C.total(counts)
        new_piles.append(C.from_ranks(hidden[i : i + k].tolist(), state.config.num_ranks))
        i += k
    hands = list(state.hands)
    for p, hand in zip(others, new_piles[: len(others)], strict=True):
        hands[p] = hand
    new_last, new_rest, new_discard = new_piles[len(others) :]
    moved = replace(state, hands=tuple(hands), pile=C.add(new_last, new_rest), discard=new_discard)
    if hide_last and last is not None:
        moved = replace(moved, last=LastPlay(last.player, Play(new_last, last.play.claim)))
    return moved


@FAST
@given(rules(), st.integers(0, 2**32 - 1))
def test_observations_never_show_hidden_cards(config: HouseRules, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for state in states_of(config, seed, "thumb")[:400]:
        for viewer in range(config.num_players):
            moved = _shuffle_hidden(state, viewer, rng)
            assert observe(moved, viewer) == observe(state, viewer)


@FAST
@given(rules(), st.integers(0, 2**32 - 1))
def test_labels_are_consistent(config: HouseRules, seed: int) -> None:
    result = play_game(config, bots("thumb", config.num_players), np.random.default_rng(seed))
    states = list(replay_states(result.log))
    for state, r in zip(states, result.records, strict=False):
        last = state.last
        could_call = last is not None and last.player != state.current_player
        assert r.claim_was_lie == (last.play.is_lie if could_call and last else None)
        if r.certain_lie:
            assert r.claim_was_lie
        assert (r.is_lie is not None) == isinstance(r.action, Play)
        if r.forced:
            assert r.leading
            assert r.is_lie


def test_full_table_games_finish_naturally() -> None:
    """Full 52-card deck, 2-7 players: every game plays out to the last player. (On tiny decks the
    rules allow endless cycles of forced, always-caught bluffs: that is what the cap is for, D27.)
    """
    for players in range(2, 8):
        config = house_config(num_players=players)
        for seed in range(8):
            result = play_game(config, bots("thumb", players), np.random.default_rng(seed))
            state = result.final_state
            assert len(state.finished) == players - 1, "hit the turn cap"
            assert sorted(state.places()) == [float(k) for k in range(1, players + 1)]
