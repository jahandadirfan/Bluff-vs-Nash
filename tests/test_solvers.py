"""Array CFR+ solver, best response and policy tables, checked against OpenSpiel on small games."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import exploitability as os_exploitability
from open_spiel.python.algorithms.expected_game_score import policy_value as os_policy_value

import bluffnash.spiel  # noqa: F401  registers python_minibluff
from bluffnash.engine.config import RulesConfig, get_config
from bluffnash.provenance import engine_fingerprint
from bluffnash.solvers.analysis import bluff_rate, draw_probability, node_weights, rates_by, summary
from bluffnash.solvers.best_response import best_response_value, exploitability, game_value
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.queries import lazy_query_infosets
from bluffnash.solvers.tree import GameTree, build_tree
from bluffnash.spiel.treesize import count_histories, count_infosets

SMALL = get_config("mini6", max_turns=4)


@pytest.fixture(scope="module")
def tree() -> GameTree:
    return build_tree(SMALL)


@pytest.fixture(scope="module")
def game() -> pyspiel.Game:
    return pyspiel.load_game("python_minibluff(config=mini6,max_turns=4)")


def random_sigma(tree: GameTree, seed: int) -> np.ndarray:
    raw = np.random.default_rng(seed).random(tree.num_pairs) + 0.05
    sums = np.bincount(tree.pair_infoset, raw, minlength=tree.num_infosets)
    return raw / sums[tree.pair_infoset]


def to_openspiel(tree: GameTree, sigma: np.ndarray, game: pyspiel.Game) -> os_policy.TabularPolicy:
    return PolicyTable.from_tree(tree, sigma).to_openspiel(game)


# --- tree ----------------------------------------------------------------------------------------


def test_tree_matches_independent_counts(tree: GameTree) -> None:
    decisions, terminals = count_histories(SMALL)
    assert tree.num_nodes == sum(decisions) + terminals
    assert int((tree.player >= 0).sum()) == sum(decisions)
    infosets, pairs = count_infosets(SMALL)
    assert tree.num_infosets == sum(infosets)
    assert tree.num_pairs == pairs


def test_tree_structure(tree: GameTree) -> None:
    roots = tree.parent < 0
    assert abs(tree.chance[roots].sum() - 1.0) < 1e-12
    assert (np.diff(tree.depth) >= 0).all(), "nodes must be sorted by depth"
    child = ~roots
    assert (tree.depth[child] == tree.depth[tree.parent[child]] + 1).all()
    assert (tree.pair_infoset[tree.pair[child]] == tree.infoset[tree.parent[child]]).all()
    # every infoset's pairs are contiguous and in codec order
    first, num = tree.infoset_first_pair, tree.infoset_num_actions
    assert (first[1:] == first[:-1] + num[:-1]).all()


# --- values and best response agree with OpenSpiel -----------------------------------------------


@pytest.mark.parametrize("seed", [None, 0, 1])
def test_game_value_and_exploitability_match_openspiel(
    tree: GameTree, game: pyspiel.Game, seed: int | None
) -> None:
    sigma = tree.uniform_policy() if seed is None else random_sigma(tree, seed)
    tab = to_openspiel(tree, sigma, game)
    expected = os_policy_value(game.new_initial_state(), [tab, tab])
    assert game_value(tree, sigma) == pytest.approx(expected[0], abs=1e-10)
    nash_conv = os_exploitability.nash_conv(game, tab, return_only_nash_conv=False)
    for p in (0, 1):
        br_value = nash_conv.player_improvements[p] + expected[p]
        assert best_response_value(tree, sigma, p) == pytest.approx(br_value, abs=1e-10)
    assert exploitability(tree, sigma) == pytest.approx(
        os_exploitability.exploitability(game, tab), abs=1e-10
    )


# --- CFR+ ----------------------------------------------------------------------------------------


def test_cfr_plus_converges_and_openspiel_agrees(tree: GameTree, game: pyspiel.Game) -> None:
    solver = CFRPlus(tree)
    first = exploitability(tree, solver.average_policy())
    solver.iterate(300)
    avg = solver.average_policy()
    final = exploitability(tree, avg)
    assert final < first
    assert final < 0.01
    assert final == pytest.approx(
        os_exploitability.exploitability(game, to_openspiel(tree, avg, game)), abs=1e-10
    )


def test_policies_are_distributions(tree: GameTree) -> None:
    solver = CFRPlus(tree)
    solver.iterate(5)
    for sigma in (solver.current_policy(), solver.average_policy()):
        sums = np.bincount(tree.pair_infoset, sigma, minlength=tree.num_infosets)
        assert np.allclose(sums, 1.0)
        assert (sigma >= 0).all()


# --- policy tables -------------------------------------------------------------------------------


def test_policy_table_round_trip(tree: GameTree, tmp_path: Path) -> None:
    sigma = random_sigma(tree, 3)
    table = PolicyTable.from_tree(tree, sigma, meta={"note": "test"})
    path = tmp_path / "policy.npz"
    table.save(path)
    loaded = PolicyTable.load(path)
    assert loaded.config == SMALL
    assert loaded.meta["note"] == "test"
    assert np.array_equal(loaded.probs, table.probs)
    key = tree.infoset_keys[7]
    assert loaded.action_probs(key) == table.action_probs(key)
    assert sum(loaded.action_probs(key).values()) == pytest.approx(1.0)


def test_policy_table_sigma_round_trip(tree: GameTree) -> None:
    sigma = random_sigma(tree, 4)
    assert np.allclose(PolicyTable.from_tree(tree, sigma).sigma_for(tree), sigma)


# --- lazy best-response query count --------------------------------------------------------------


def test_lazy_queries_uniform_needs_every_infoset(tree: GameTree) -> None:
    for p in (0, 1):
        needed = lazy_query_infosets(tree, tree.uniform_policy(), player=p)
        assert needed == int((tree.infoset_player == p).sum())


def test_lazy_queries_deterministic_policy_needs_fewer(tree: GameTree) -> None:
    solver = CFRPlus(tree)
    solver.iterate(50)
    sharp = solver.average_policy()
    sharp = sharp == np.maximum.reduceat(sharp, tree.infoset_first_pair)[tree.pair_infoset]
    sharp = (
        sharp
        / np.bincount(tree.pair_infoset, sharp, minlength=tree.num_infosets)[tree.pair_infoset]
    )
    assert lazy_query_infosets(tree, sharp, player=0) < int((tree.infoset_player == 0).sum())


def test_tree_rejects_more_than_two_players() -> None:
    cfg = RulesConfig(num_players=3, num_ranks=3, num_suits=2, hand_size=2, min_play=1,
                      max_play=2, max_turns=2)  # fmt: skip
    with pytest.raises(ValueError, match="two-player"):
        build_tree(cfg)


# --- analysis: rates recomputed by walking the engine directly -----------------------------------


def _engine_rates(table: PolicyTable) -> dict[str, tuple[float, float]]:
    """(weighted action prob, weight) sums per statistic, from an independent recursive walk."""
    from bluffnash.engine.actions import Challenge, Play
    from bluffnash.engine.infoset import extend_info, initial_tokens
    from bluffnash.engine.labels import honest_option_available
    from bluffnash.engine.state import GameState, Phase, apply, legal_actions, new_game
    from bluffnash.spiel.minibluff import ActionCodec, enumerate_deals

    codec = ActionCodec(SMALL)
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

    def walk(s: GameState, infos: tuple[str, ...], reach: float) -> None:
        if s.is_terminal:
            return
        p = s.current_player
        probs = table.action_probs(infos[p])
        moves = legal_actions(s)
        if s.phase is Phase.CHALLENGE:
            pc = sum(probs[codec.encode(a)] for a in moves if isinstance(a, Challenge))
            assert s.pending is not None
            truth = "lie" if s.pending.play.is_lie else "truth"
            for k in (f"p{p}_call", f"p{p}_call_{truth}"):
                acc[k][0] += reach * pc
                acc[k][1] += reach
        elif honest_option_available(s, moves):
            pl = sum(probs[codec.encode(a)] for a in moves if isinstance(a, Play) and a.is_lie)
            acc[f"p{p}_bluff"][0] += reach * pl
            acc[f"p{p}_bluff"][1] += reach
        for a in moves:
            q = probs[codec.encode(a)]
            if q > 0:
                child = apply(s, a)
                walk(child, tuple(extend_info(infos[i], s, child, i) for i in (0, 1)), reach * q)

    for deal in enumerate_deals(SMALL):
        root = new_game(SMALL, deal.hands, deal.dead)
        walk(root, (initial_tokens(root, 0), initial_tokens(root, 1)), float(deal.probability))
    return {k: (v[0] / v[1], v[1]) for k, v in acc.items()}


def test_summary_rates_match_engine_walk(tree: GameTree) -> None:
    sigma = random_sigma(tree, 5)
    expected = _engine_rates(PolicyTable.from_tree(tree, sigma))
    got = summary(tree, sigma)
    for p in (0, 1):
        for name, ref in (
            (f"p{p}_bluff", f"p{p}_bluff"),
            (f"p{p}_call", f"p{p}_call"),
            (f"p{p}_call_vs_truth", f"p{p}_call_truth"),
        ):
            assert got[name].rate == pytest.approx(expected[ref][0], abs=1e-12)
            assert got[name].weight == pytest.approx(expected[ref][1], abs=1e-12)
        lie_w = got[f"p{p}_call_vs_lie_certain"].weight + got[f"p{p}_call_vs_lie_uncertain"].weight
        assert lie_w == pytest.approx(expected[f"p{p}_call_lie"][1], abs=1e-12)


def test_rates_by_pile_partition_the_total(tree: GameTree) -> None:
    sigma = random_sigma(tree, 6)
    total = bluff_rate(tree, sigma)
    parts = rates_by(tree, sigma, tree.node_pile, "bluff")
    assert sum(r.weight for r in parts.values()) == pytest.approx(total.weight)
    mixed = sum(r.rate * r.weight for r in parts.values() if r.weight > 0) / total.weight
    assert mixed == pytest.approx(total.rate)


def test_tree_save_load_round_trip(tree: GameTree, tmp_path: Path) -> None:
    path = tmp_path / "tree.npz"
    tree.save(path)
    loaded = GameTree.load(path)
    assert loaded.config == tree.config
    assert loaded.infoset_keys == tree.infoset_keys
    assert loaded.engine_hash == tree.engine_hash == engine_fingerprint()
    assert np.array_equal(loaded.pair_action, tree.pair_action)
    assert exploitability(loaded, loaded.uniform_policy()) == exploitability(
        tree, tree.uniform_policy()
    )


def test_provenance_records_commit_and_versions() -> None:
    from bluffnash.provenance import provenance

    info = provenance()
    assert info["packages"]["numpy"] == np.__version__
    assert info["git_commit"] is None or len(info["git_commit"]) == 40


def test_matches_openspiel_on_same_rank_rules() -> None:
    """A second rule set: passes, set-asides and next-only challenges (mini6 never uses them)."""
    cfg = RulesConfig(num_players=2, num_ranks=3, num_suits=2, hand_size=2, min_play=1,
                      max_play=2, claim_mode="same_rank", challenge_rights="next_only",
                      max_turns=4)  # fmt: skip
    small = build_tree(cfg)
    game = pyspiel.load_game("python_minibluff", {"rules": cfg.model_dump_json()})
    assert game.rules == cfg
    solver = CFRPlus(small)
    solver.iterate(20)
    sigma = solver.average_policy()
    tab = PolicyTable.from_tree(small, sigma).to_openspiel(game)
    expected = os_policy_value(game.new_initial_state(), [tab, tab])
    assert game_value(small, sigma) == pytest.approx(expected[0], abs=1e-10)
    assert exploitability(small, sigma) == pytest.approx(
        os_exploitability.exploitability(game, tab), abs=1e-10
    )


def test_policy_table_maps_onto_a_different_tree_by_key(tree: GameTree) -> None:
    """Every cap-3 decision also exists, with the same key and actions, in the cap-4 tree."""
    table = PolicyTable.from_tree(tree, random_sigma(tree, 8))
    smaller = build_tree(get_config("mini6", max_turns=3))
    sigma = table.sigma_for(smaller)
    for i in (0, 5, smaller.num_infosets - 1):
        lo = int(smaller.infoset_first_pair[i])
        probs = table.action_probs(smaller.infoset_keys[i])
        for k in range(int(smaller.infoset_num_actions[i])):
            assert sigma[lo + k] == probs[int(smaller.pair_action[lo + k])]
    assert smaller.infoset_keys[0] in table


def test_draw_probability_is_a_probability(tree: GameTree) -> None:
    sigma = tree.uniform_policy()
    terminal_mass = float(node_weights(tree, sigma)[tree.player < 0].sum())
    assert terminal_mass == pytest.approx(1.0)
    assert 0.0 < draw_probability(tree, sigma) < terminal_mass
