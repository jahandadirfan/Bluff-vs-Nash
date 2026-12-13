"""MiniBluff as an OpenSpiel game: encoding, chance deal, information states, engine agreement."""

import itertools
from collections import Counter
from fractions import Fraction

import numpy as np
import pyspiel
import pytest

from bluffnash.engine import cards as C
from bluffnash.engine.actions import CHALLENGE, DECLINE, Play
from bluffnash.engine.config import MINI6, MINI8, get_config
from bluffnash.engine.state import apply, legal_actions, new_game
from bluffnash.spiel.minibluff import ActionCodec, enumerate_deals  # registers the game

A, TWO = 0, 1


def load(name: str = "mini6", **params: int) -> pyspiel.Game:
    extra = "".join(f",{k}={v}" for k, v in params.items())
    return pyspiel.load_game(f"python_minibluff(config={name}{extra})")


def deal_state(game: pyspiel.Game, hands: tuple[C.Counts, ...], dead: C.Counts) -> pyspiel.State:
    state = game.new_initial_state()
    deals = enumerate_deals(game.rules)
    state.apply_action(next(i for i, d in enumerate(deals) if (d.hands, d.dead) == (hands, dead)))
    return state


# --- registration and game info ------------------------------------------------------------------


def test_game_loads_by_name_with_overrides() -> None:
    game = load("mini8", max_turns=14)
    assert game.num_players() == 2
    assert game.rules.max_turns == 14
    assert game.rules.hand_size == MINI8.hand_size
    assert game.get_type().information == pyspiel.GameType.Information.IMPERFECT_INFORMATION
    assert (game.min_utility(), game.max_utility()) == (-1.0, 1.0)


def test_default_config_is_mini6() -> None:
    assert pyspiel.load_game("python_minibluff").rules == MINI6


# --- action encoding -----------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", [MINI6, MINI8, get_config("mini10")])
def test_codec_round_trips_every_action(cfg: object) -> None:
    codec = ActionCodec(cfg)  # type: ignore[arg-type]
    assert len(set(codec.actions)) == codec.num_actions
    for i, action in enumerate(codec.actions):
        assert codec.encode(action) == i
        assert codec.decode(i) == action


def test_codec_covers_every_legal_engine_action() -> None:
    codec = ActionCodec(MINI8)
    s = new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1))
    for action in legal_actions(s):
        codec.encode(action)  # raises KeyError if missing


# --- chance deal ---------------------------------------------------------------------------------


def test_deal_probabilities_match_brute_force_shuffles() -> None:
    """Every ordering of the 6 physical cards is equally likely; tally the deals they produce."""
    cfg = MINI6
    deck = [r for r in range(cfg.num_ranks) for _ in range(cfg.num_suits)]
    tally: Counter[tuple[tuple[C.Counts, ...], C.Counts]] = Counter()
    perms = list(itertools.permutations(range(len(deck))))
    for perm in perms:
        ranks = [deck[i] for i in perm]
        h = cfg.hand_size
        hands = tuple(C.from_ranks(ranks[p * h : (p + 1) * h], cfg.num_ranks) for p in range(2))
        tally[(hands, C.from_ranks(ranks[2 * h :], cfg.num_ranks))] += 1
    deals = enumerate_deals(cfg)
    assert len(deals) == len(tally)
    for d in deals:
        assert Fraction(tally[(d.hands, d.dead)], len(perms)) == d.probability


def test_deal_outcomes_are_valid_and_sum_to_one() -> None:
    deals = enumerate_deals(MINI8)
    assert sum(d.probability for d in deals) == 1
    for d in deals:
        new_game(MINI8, d.hands, d.dead)  # validates the deal


def test_initial_state_is_single_chance_node() -> None:
    state = load().new_initial_state()
    assert state.is_chance_node()
    outcomes = state.chance_outcomes()
    assert len(outcomes) == len(enumerate_deals(MINI6))
    assert abs(sum(p for _, p in outcomes) - 1.0) < 1e-12
    state.apply_action(outcomes[0][0])
    assert state.current_player() == 0


# --- agreement with the engine ------------------------------------------------------------------


def test_legal_actions_match_engine() -> None:
    game = load("mini8")
    state = deal_state(game, ((2, 1, 0, 0), (0, 1, 1, 1)), (0, 0, 1, 1))
    codec = game.codec
    assert [codec.decode(a) for a in state.legal_actions()] == sorted(
        legal_actions(state.engine_state), key=codec.encode
    )


@pytest.mark.parametrize("name", ["mini6", "mini8", "mini10"])
def test_random_playthroughs_agree_with_engine_replay(name: str) -> None:
    game = load(name)
    rng = np.random.default_rng(0)
    for _ in range(200):
        state = game.new_initial_state()
        outcomes = state.chance_outcomes()
        deal_id = outcomes[int(rng.integers(len(outcomes)))][0]
        state.apply_action(deal_id)
        deal = enumerate_deals(game.rules)[deal_id]
        engine = new_game(game.rules, deal.hands, deal.dead)
        while not state.is_terminal():
            action_id = int(rng.choice(state.legal_actions()))
            state.apply_action(action_id)
            engine = apply(engine, game.codec.decode(action_id))
        assert state.engine_state == engine
        assert state.returns() == list(engine.returns())


def test_openspiel_random_simulation_checks_pass() -> None:
    pyspiel.random_sim_test(load("mini6"), num_sims=50, serialize=False, verbose=False)


def test_clone_is_independent() -> None:
    state = deal_state(load("mini8"), ((2, 1, 0, 0), (0, 1, 1, 1)), (0, 0, 1, 1))
    copy = state.clone()
    copy.apply_action(copy.legal_actions()[0])
    assert state.history() != copy.history()
    assert state.engine_state.turn == 0


# --- information states --------------------------------------------------------------------------


def test_information_state_has_perfect_recall_of_own_plays() -> None:
    """Same current hand and same public history, but p0 told the truth in one game and lied in the
    other. p0 remembers which, so the two must be different information states."""
    game = load("mini6")  # ranks A, 2, 3; two of each; hands of 2
    honest = deal_state(game, ((2, 0, 0), (0, 1, 1)), (0, 1, 1))
    liar = deal_state(game, ((1, 1, 0), (1, 0, 1)), (0, 1, 1))
    honest.apply_action(game.codec.encode(Play((1, 0, 0), A)))
    liar.apply_action(game.codec.encode(Play((0, 1, 0), A)))
    assert honest.engine_state.hands[0] == liar.engine_state.hands[0] == (1, 0, 0)
    assert honest.information_state_string(0) != liar.information_state_string(0)
    assert honest.observation_string(0) == liar.observation_string(0)  # Markov view forgets


def test_information_state_ignores_hidden_cards() -> None:
    game = load("mini8")
    s1 = deal_state(game, ((2, 1, 0, 0), (0, 1, 1, 1)), (0, 0, 1, 1))
    s2 = deal_state(game, ((2, 1, 0, 0), (0, 1, 2, 0)), (0, 0, 0, 2))  # p1/dead differ
    for action in (Play((1, 0, 0, 0), A), DECLINE):
        s1.apply_action(game.codec.encode(action))
        s2.apply_action(game.codec.encode(action))
    assert s1.information_state_string(0) == s2.information_state_string(0)
    assert s1.information_state_string(1) != s2.information_state_string(1)


def test_information_state_includes_cards_picked_up() -> None:
    game = load("mini8")
    s = deal_state(game, ((2, 1, 0, 0), (0, 1, 1, 1)), (0, 0, 1, 1))
    s.apply_action(game.codec.encode(Play((1, 0, 0, 0), A)))
    s.apply_action(game.codec.encode(CHALLENGE))
    assert "[A234]" in s.information_state_string(1)  # p1 saw the Ace they picked up


def test_rules_parameter_loads_any_valid_config() -> None:
    cfg = get_config("mini6", claim_mode="same_rank", max_turns=5)
    game = pyspiel.load_game("python_minibluff", {"rules": cfg.model_dump_json()})
    assert game.rules == cfg
    with pytest.raises(ValueError, match="validation error"):
        pyspiel.load_game("python_minibluff", {"rules": '{"num_players": 1}'})
