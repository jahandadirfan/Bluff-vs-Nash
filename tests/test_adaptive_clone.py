"""The imitation of a recorded player, and the per-information-set features it groups by."""

from typing import Any

import numpy as np
import pytest

from bluffnash.adaptive.clone import clone_policy
from bluffnash.adaptive.features import infoset_features
from bluffnash.engine.actions import action_to_dict
from bluffnash.engine.config import get_config
from bluffnash.solvers.tree import GameTree, build_tree
from bluffnash.spiel.minibluff import ActionCodec

SMALL = get_config("mini6", max_turns=4)


@pytest.fixture(scope="module")
def tree() -> GameTree:
    return build_tree(SMALL)


def rows_choosing(tree: GameTree, infoset: int, pair: int, times: int) -> list[dict[str, Any]]:
    action = ActionCodec(tree.config).decode(int(tree.pair_action[pair]))
    row = {"infoset": tree.infoset_keys[infoset], "action": action_to_dict(action)}
    return [row] * times


def challenge_infosets(tree: GameTree) -> np.ndarray:
    return np.unique(tree.pair_infoset[tree.pair_is_challenge])


def assert_distribution(tree: GameTree, sigma: np.ndarray) -> None:
    sums = np.bincount(tree.pair_infoset, sigma, minlength=tree.num_infosets)
    assert np.allclose(sums, 1.0)
    assert (sigma >= 0).all()


def test_features_mark_challenge_and_forced_sets(tree: GameTree) -> None:
    f = infoset_features(tree)
    challenge = np.zeros(tree.num_infosets, dtype=bool)
    challenge[challenge_infosets(tree)] = True
    assert np.array_equal(f.challenge, challenge)
    assert not (f.forced & f.challenge).any()
    assert not (f.certain_lie & ~f.challenge).any()
    assert (f.pile[f.challenge] >= 1).all(), "a call decision always has the claim in the pile"


def test_with_no_data_the_clone_is_a_valid_strategy(tree: GameTree) -> None:
    assert_distribution(tree, clone_policy(tree, []))


def test_a_repeated_choice_dominates_its_information_set(tree: GameTree) -> None:
    infoset = int(challenge_infosets(tree)[0])
    lo = int(tree.infoset_first_pair[infoset])
    call = lo + int(np.argmax(tree.pair_is_challenge[lo : lo + 2]))
    sigma = clone_policy(tree, rows_choosing(tree, infoset, call, 9))
    assert sigma[call] >= 0.9
    assert_distribution(tree, sigma)


def test_unseen_sets_borrow_the_habit_of_similar_ones(tree: GameTree) -> None:
    f = infoset_features(tree)
    sets = challenge_infosets(tree)
    uncertain = [int(i) for i in sets if not f.certain_lie[i]]
    seen, unseen = uncertain[: len(uncertain) // 2], uncertain[len(uncertain) // 2 :]
    rows = []
    for i in seen:
        lo = int(tree.infoset_first_pair[i])
        call = lo + int(np.argmax(tree.pair_is_challenge[lo : lo + 2]))
        rows += rows_choosing(tree, i, call, 1)
    sigma = clone_policy(tree, rows)
    call_prob = sigma[tree.pair_is_challenge]
    by_set = dict(zip(tree.pair_infoset[tree.pair_is_challenge].tolist(), call_prob, strict=True))
    assert min(by_set[i] for i in unseen) > 0.9, "an always-caller should look like one everywhere"


def test_never_lying_when_honesty_is_possible_carries_over(tree: GameTree) -> None:
    f = infoset_features(tree)
    voluntary = [i for i in range(tree.num_infosets) if not f.challenge[i] and not f.forced[i]]
    rows = []
    for i in voluntary[::2]:
        lo = int(tree.infoset_first_pair[i])
        hi = lo + int(tree.infoset_num_actions[i])
        honest = [p for p in range(lo, hi) if not tree.pair_is_lie[p]]
        rows += rows_choosing(tree, i, honest[0], 1)
    sigma = clone_policy(tree, rows)
    lie = np.bincount(tree.pair_infoset, sigma * tree.pair_is_lie, minlength=tree.num_infosets)
    assert lie[voluntary[1::2]].max() < 0.05


def test_rejects_rows_from_another_game(tree: GameTree) -> None:
    with pytest.raises(ValueError, match="not in the game tree"):
        clone_policy(tree, [{"infoset": "p0:nonsense", "action": {"type": "challenge"}}])
