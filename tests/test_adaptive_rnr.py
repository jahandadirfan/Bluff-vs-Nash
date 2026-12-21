"""Restricted Nash response: the dial between equilibrium play and the best reply to a model."""

import numpy as np
import pytest

from bluffnash.adaptive.rnr import RestrictedNashResponse, combine_seats, seat_values
from bluffnash.engine.config import get_config
from bluffnash.solvers.best_response import best_response_value, game_value
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.tree import F64, GameTree, build_tree

SMALL = get_config("mini6", max_turns=4)
ITERATIONS = 400
TOL = 0.02


@pytest.fixture(scope="module")
def tree() -> GameTree:
    return build_tree(SMALL)


@pytest.fixture(scope="module")
def nash(tree: GameTree) -> F64:
    solver = CFRPlus(tree)
    solver.iterate(ITERATIONS)
    return solver.average_policy()


def overcaller(tree: GameTree, nash: F64) -> F64:
    """Nash, except it calls every claim and never lies when it has a choice."""
    sigma = nash.copy()
    challenge_sets = np.unique(tree.pair_infoset[tree.pair_is_challenge])
    honest_sets = np.unique(tree.pair_infoset[~tree.pair_is_lie & ~tree.pair_is_challenge])
    in_challenge = np.isin(tree.pair_infoset, challenge_sets)
    in_honest = np.isin(tree.pair_infoset, honest_sets) & ~in_challenge
    sigma = np.where(in_challenge, tree.pair_is_challenge.astype(float), sigma)
    honest_play = in_honest & ~tree.pair_is_lie
    weight = np.where(in_honest, np.where(honest_play, 1.0, 0.0), sigma)
    sums = np.bincount(tree.pair_infoset, weight, minlength=tree.num_infosets)
    return weight / sums[tree.pair_infoset]


@pytest.mark.parametrize("seat", [0, 1])
def test_weight_zero_is_the_equilibrium(tree: GameTree, nash: F64, seat: int) -> None:
    model = overcaller(tree, nash)
    sigma = RestrictedNashResponse(tree, seat).solve(model, weight=0.0, iterations=ITERATIONS)
    worst, _ = seat_values(tree, sigma, model, seat)
    nash_worst, _ = seat_values(tree, nash, model, seat)
    assert worst == pytest.approx(nash_worst, abs=TOL)


@pytest.mark.parametrize("seat", [0, 1])
def test_weight_one_is_the_best_reply_to_the_model(tree: GameTree, nash: F64, seat: int) -> None:
    model = overcaller(tree, nash)
    sigma = RestrictedNashResponse(tree, seat).solve(model, weight=1.0, iterations=ITERATIONS)
    _, vs_model = seat_values(tree, sigma, model, seat)
    assert vs_model == pytest.approx(best_response_value(tree, model, seat), abs=TOL)


@pytest.mark.parametrize("seat", [0, 1])
def test_more_weight_trades_safety_for_profit(tree: GameTree, nash: F64, seat: int) -> None:
    model = overcaller(tree, nash)
    solver = RestrictedNashResponse(tree, seat)
    points = [
        seat_values(tree, solver.solve(model, w, ITERATIONS), model, seat) for w in (0, 0.5, 1)
    ]
    worst = [p[0] for p in points]
    profit = [p[1] for p in points]
    assert profit[0] <= profit[1] + TOL <= profit[2] + 2 * TOL
    assert worst[0] + TOL >= worst[1] >= worst[2] - TOL
    assert profit[2] > profit[0] + 0.02, "an overcaller should be exploitable"


def test_against_an_equilibrium_model_there_is_nothing_to_gain(tree: GameTree, nash: F64) -> None:
    sigma = RestrictedNashResponse(tree, 0).solve(nash, weight=0.8, iterations=ITERATIONS)
    _, vs_model = seat_values(tree, sigma, nash, 0)
    assert vs_model == pytest.approx(game_value(tree, nash), abs=TOL)


def test_combine_seats_takes_each_seat_from_its_own_solve(tree: GameTree, nash: F64) -> None:
    a, b = np.full(tree.num_pairs, 0.25), np.full(tree.num_pairs, 0.75)
    both = combine_seats(tree, a, b)
    assert np.all(both[tree.pair_player == 0] == 0.25)
    assert np.all(both[tree.pair_player == 1] == 0.75)


def test_rejects_weights_outside_zero_one(tree: GameTree, nash: F64) -> None:
    with pytest.raises(ValueError, match="weight"):
        RestrictedNashResponse(tree, 0).solve(nash, weight=1.5, iterations=1)
