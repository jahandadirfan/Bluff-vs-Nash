"""Information-state strings and tree counting: exhaustive checks on small games.

CFR is only correct if information-state strings partition histories exactly the way a player's
knowledge does: no two different knowledge states share a string (collision) and no knowledge state
is split across strings (over-split). These tests compare the strings with an independent "oracle"
built directly from what a player saw and did, over every history of small games.
"""

import itertools
from collections import defaultdict
from fractions import Fraction
from typing import Any

import numpy as np
import pyspiel
import pytest
from open_spiel.python.algorithms import cfr, exploitability

from bluffnash.engine import cards as C
from bluffnash.engine.config import MINI6, RulesConfig, full_config, get_config
from bluffnash.engine.events import PlayEvent, RevealEvent
from bluffnash.engine.infoset import (
    compact,
    event_token,
    extend_info,
    information_state,
    initial_tokens,
)
from bluffnash.engine.state import GameState, apply, legal_actions, new_game, new_random_game
from bluffnash.spiel.minibluff import enumerate_deals
from bluffnash.spiel.treesize import count_histories, count_infosets

Oracle = tuple[Any, ...]


def oracle_key(dealt: C.Counts, state: GameState, own: tuple[Any, ...], player: int) -> Oracle:
    """What ``player`` knows, built without the string code: dealt hand, public events, own exact
    actions, and the pile contents they picked up."""
    return (player, dealt, state.history, own)


def walk(config: RulesConfig) -> tuple[dict[str, set[Oracle]], dict[Oracle, set[str]], bool]:
    """Map info strings <-> oracle keys at every decision node; check legal actions per string."""
    by_string: dict[str, set[Oracle]] = defaultdict(set)
    by_oracle: dict[Oracle, set[str]] = defaultdict(set)
    legal_by_string: dict[str, tuple[Any, ...]] = {}
    consistent = True
    n = config.num_players
    for deal in enumerate_deals(config):
        root = new_game(config, deal.hands, deal.dead)
        infos = tuple(initial_tokens(root, p) for p in range(n))
        own: tuple[tuple[Any, ...], ...] = ((),) * n
        stack = [(root, infos, own)]
        while stack:
            s, infos, own = stack.pop()
            if s.is_terminal:
                continue
            p = s.current_player
            moves = tuple(legal_actions(s))
            by_string[infos[p]].add(oracle_key(deal.hands[p], s, own[p], p))
            by_oracle[oracle_key(deal.hands[p], s, own[p], p)].add(infos[p])
            if legal_by_string.setdefault(infos[p], moves) != moves:
                consistent = False
            for a in moves:
                child = apply(s, a)
                new_own = list(own)
                new_own[p] = (*own[p], a)
                reveal = child.history[-1] if child.history else None
                if isinstance(reveal, RevealEvent) and len(child.history) > len(s.history):
                    new_own[reveal.taker] = (*new_own[reveal.taker], ("took", s.pile))
                child_infos = tuple(extend_info(i, s, child, q) for q, i in enumerate(infos))
                stack.append((child, child_infos, tuple(new_own)))
    return by_string, by_oracle, consistent


@pytest.mark.parametrize(
    "config",
    [
        get_config("mini6", max_turns=5),
        get_config("mini8", max_turns=3),
        RulesConfig(
            num_players=3,
            num_ranks=3,
            num_suits=2,
            hand_size=2,
            min_play=1,
            max_play=2,
            claim_mode="same_rank",
            max_turns=3,
        ),
        RulesConfig(
            num_players=2,
            num_ranks=3,
            num_suits=2,
            hand_size=2,
            min_play=1,
            max_play=2,
            claim_mode="same_rank",
            challenge_rights="next_only",
            max_turns=4,
        ),
    ],
    ids=["mini6-cap5", "mini8-cap3", "3p-same_rank-cap3", "2p-same_rank-next_only-cap4"],
)
def test_info_strings_partition_histories_exactly_like_player_knowledge(
    config: RulesConfig,
) -> None:
    by_string, by_oracle, consistent = walk(config)
    collisions = [s for s, keys in by_string.items() if len(keys) > 1]
    over_splits = [k for k, strings in by_oracle.items() if len(strings) > 1]
    assert not collisions, collisions[:3]
    assert not over_splits
    assert consistent, "histories sharing an information state must have the same legal actions"


def test_batch_and_incremental_info_states_agree_on_full_game() -> None:
    cfg = full_config(3)
    rng = np.random.default_rng(1)
    states = [new_random_game(cfg, rng)]
    while not states[-1].is_terminal and len(states) < 300:
        moves = legal_actions(states[-1])
        states.append(apply(states[-1], moves[int(rng.integers(len(moves)))]))
    for p in range(3):
        info = initial_tokens(states[0], p)
        for before, after in itertools.pairwise(states):
            info = extend_info(info, before, after, p)
        assert info == information_state(states, p)


def test_tokens_unambiguous_with_rank_ten() -> None:
    """13 ranks include the two-character "10": hand strings and play tokens must stay unique."""
    every_hand_up_to_4 = [
        h for size in range(5) for h in C.sub_multisets((4,) * 13, size)
    ]  # all count vectors with at most 4 cards
    assert len({compact(h) for h in every_hand_up_to_4}) == len(every_hand_up_to_4)
    plays = [PlayEvent(p, n, r) for p in range(6) for n in range(1, 5) for r in range(13)]
    assert len({event_token(e) for e in plays}) == len(plays)


def test_markov_observation_string_ignores_hidden_cards() -> None:
    game = pyspiel.load_game("python_minibluff(config=mini8)")
    deals = enumerate_deals(game.rules)
    ids = {(d.hands, d.dead): i for i, d in enumerate(deals)}
    s1, s2 = game.new_initial_state(), game.new_initial_state()
    s1.apply_action(ids[((2, 1, 0, 0), (0, 1, 1, 1)), (0, 0, 1, 1)])
    s2.apply_action(ids[((2, 1, 0, 0), (0, 1, 2, 0)), (0, 0, 0, 2)])
    assert s1.observation_string(0) == s2.observation_string(0)
    assert s1.observation_string(1) != s2.observation_string(1)


# --- chance ids, tree counts and the OpenSpiel solver contract -----------------------------------


def test_deal_ids_are_stable() -> None:
    """Saved strategies refer to deals by chance-outcome id, so the order must never change."""
    deals = enumerate_deals(MINI6)
    assert len(deals) == 21
    assert (deals[0].hands, deals[0].dead, deals[0].probability) == (
        ((0, 0, 2), (0, 2, 0)),
        (2, 0, 0),
        Fraction(1, 90),
    )
    assert (deals[-1].hands, deals[-1].dead) == (((2, 0, 0), (0, 2, 0)), (0, 0, 2))


def test_mini10_deal_probabilities_sum_to_one() -> None:
    assert sum(d.probability for d in enumerate_deals(get_config("mini10"))) == 1


def brute_force_counts(config: RulesConfig) -> tuple[list[int], int, list[set[str]]]:
    decisions, terminals = [0] * config.num_players, 0
    infosets: list[set[str]] = [set() for _ in range(config.num_players)]
    for deal in enumerate_deals(config):
        root = new_game(config, deal.hands, deal.dead)
        stack = [(root, tuple(initial_tokens(root, p) for p in range(config.num_players)))]
        while stack:
            s, infos = stack.pop()
            if s.is_terminal:
                terminals += 1
                continue
            decisions[s.current_player] += 1
            infosets[s.current_player].add(infos[s.current_player])
            for a in legal_actions(s):
                child = apply(s, a)
                stack.append(
                    (child, tuple(extend_info(i, s, child, q) for q, i in enumerate(infos)))
                )
    return decisions, terminals, infosets


def test_memoised_counts_match_brute_force() -> None:
    cfg = get_config("mini6", max_turns=5)
    decisions, terminals, infosets = brute_force_counts(cfg)
    assert count_histories(cfg) == (tuple(decisions), terminals)
    counts, _ = count_infosets(cfg)
    assert counts == tuple(len(s) for s in infosets)


def test_openspiel_cfr_and_exploitability_run_and_improve() -> None:
    game = pyspiel.load_game("python_minibluff(config=mini6,max_turns=3)")
    solver = cfr.CFRPlusSolver(game)
    start = exploitability.exploitability(game, solver.average_policy())
    for _ in range(30):
        solver.evaluate_and_update_policy()
    end = exploitability.exploitability(game, solver.average_policy())
    assert end < start
    assert end < 0.05
