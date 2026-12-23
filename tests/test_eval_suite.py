"""Phase 6 evaluation suite, checked on bots whose answers are known in advance.

Uses mini6 at cap 4 (small enough to build and solve in seconds). CFR played against itself must
look like CFR; bots with a fixed habit (never call, always call, always bluff) must show exactly
that habit, lose value where the solved game says they should, and be exploitable.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from bluffnash.engine.actions import Action, Challenge, Decline, Play
from bluffnash.engine.config import get_config
from bluffnash.engine.observation import Observation
from bluffnash.engine.play import RandomAgent
from bluffnash.eval.exploit import measure_policy, strategy_exploitability
from bluffnash.eval.match import MatchGame, duplicate_deals, play_duplicate
from bluffnash.eval.metrics import (
    ValueTable,
    evaluate,
    paired_differences,
    ratio_estimate,
    situational,
    to_jsonable,
)
from bluffnash.eval.report import render
from bluffnash.eval.run import EvalConfig, load_llm_run, run_eval
from bluffnash.eval.strategies import (
    BOTS,
    AlwaysBluffBot,
    NeverCallBot,
    PolicyStrategy,
    SampledStrategy,
    StrategyAgent,
)
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.solvers.best_response import exploitability, game_value, reaches
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.queries import lazy_query_infosets
from bluffnash.solvers.tree import F64, GameTree, build_tree
from bluffnash.solvers.values import action_values, best_response_action_values

SMALL = get_config("mini6", max_turns=4)
DEALS = 120


@pytest.fixture(scope="module")
def tree() -> GameTree:
    return build_tree(SMALL)


@pytest.fixture(scope="module")
def cfr_sigma(tree: GameTree) -> F64:
    solver = CFRPlus(tree)
    solver.iterate(1500)
    return solver.average_policy()


@pytest.fixture(scope="module")
def cfr(tree: GameTree, cfr_sigma: F64) -> PolicyPlayer:
    return PolicyPlayer(PolicyTable.from_tree(tree, cfr_sigma))


@pytest.fixture(scope="module")
def values(tree: GameTree, cfr_sigma: F64) -> ValueTable:
    return ValueTable.from_tree(tree, cfr_sigma)


def match(cfr: PolicyPlayer, strategy: object, seed: int = 0) -> list[MatchGame]:
    deals = duplicate_deals(SMALL, DEALS, seed)
    agent = StrategyAgent(strategy)  # type: ignore[arg-type]
    return list(play_duplicate(deals, agent, cfr, seed=seed + 1))


# --- action values -------------------------------------------------------------------------------


def test_action_values_match_the_change_in_game_value(tree: GameTree) -> None:
    """q(a) - V(I) must equal the change in the mover's game value when I switches to a pure a,
    divided by the mover's own reach and the others' weight at I (perfect recall)."""
    rng = np.random.default_rng(4)
    raw = rng.random(tree.num_pairs) + 0.05
    sigma = (
        raw / np.bincount(tree.pair_infoset, raw, minlength=tree.num_infosets)[tree.pair_infoset]
    )
    q = action_values(tree, sigma)
    r = reaches(tree, sigma)
    base = game_value(tree, sigma)
    checked = 0
    for i in rng.choice(tree.num_infosets, 40, replace=False):
        nodes = np.nonzero(tree.infoset == i)[0]
        p = int(tree.infoset_player[i])
        sign = 1.0 if p == 0 else -1.0
        own = r[p][nodes[0]]
        weight = float((r[1 - p][nodes] * tree.chance[nodes]).sum())
        lo = int(tree.infoset_first_pair[i])
        hi = lo + int(tree.infoset_num_actions[i])
        v_info = float((sigma[lo:hi] * q[lo:hi]).sum())
        for pair in range(lo, hi):
            pure = sigma.copy()
            pure[lo:hi] = 0.0
            pure[pair] = 1.0
            delta = sign * (game_value(tree, pure) - base)
            assert q[pair] - v_info == pytest.approx(delta / (own * weight), abs=1e-9)
            checked += 1
    assert checked > 40


def test_best_reply_values_beat_following_sigma_and_agree_at_the_end(tree: GameTree) -> None:
    """Continuing with the best reply is never worse than continuing with sigma, and the two agree
    on moves that end the game (no later choices to improve)."""
    rng = np.random.default_rng(5)
    raw = rng.random(tree.num_pairs) + 0.05
    sigma = (
        raw / np.bincount(tree.pair_infoset, raw, minlength=tree.num_infosets)[tree.pair_infoset]
    )
    follow, best = action_values(tree, sigma), best_response_action_values(tree, sigma)
    assert np.array_equal(np.isnan(follow), np.isnan(best))
    ok = ~np.isnan(best)
    assert (best[ok] >= follow[ok] - 1e-9).all()
    child = np.nonzero(tree.parent >= 0)[0]
    ends = np.zeros(tree.num_pairs, dtype=bool)
    leads_on = np.zeros(tree.num_pairs, dtype=bool)
    ends[tree.pair[child[tree.player[child] < 0]]] = True
    leads_on[tree.pair[child[tree.player[child] >= 0]]] = True
    final = ends & ~leads_on & ok
    assert final.sum() > 50
    assert best[final] == pytest.approx(follow[final], abs=1e-12)
    assert (best[ok & leads_on] > follow[ok & leads_on] + 1e-6).any()


def test_equilibrium_moves_where_play_goes_give_up_nothing(tree: GameTree, cfr_sigma: F64) -> None:
    q = best_response_action_values(tree, cfr_sigma)
    best = np.maximum.reduceat(np.nan_to_num(q, nan=-np.inf), tree.infoset_first_pair)
    r0, r1 = reaches(tree, cfr_sigma)
    full = r0 * r1 * tree.chance
    weight = np.zeros(tree.num_infosets)
    decisions = tree.player >= 0
    np.add.at(weight, tree.infoset[decisions], full[decisions])
    used = (cfr_sigma > 0.05) & (weight[tree.pair_infoset] > 1e-4)
    gap = best[tree.pair_infoset] - q
    assert used.sum() > 100
    assert float(gap[used].max()) < 0.01


# --- bots ----------------------------------------------------------------------------------------


def legal_spots(n: int = 300) -> list[tuple[Observation, Sequence[Action]]]:
    from bluffnash.engine.observation import observe
    from bluffnash.engine.state import apply, legal_actions, new_random_game

    rng = np.random.default_rng(1)
    spots: list[tuple[Observation, Sequence[Action]]] = []
    while len(spots) < n:
        state = new_random_game(SMALL, rng)
        while not state.is_terminal:
            legal = legal_actions(state)
            spots.append((observe(state, state.current_player), legal))
            state = apply(state, legal[int(rng.integers(len(legal)))])
    return spots


@pytest.mark.parametrize("name", sorted(BOTS))
def test_bots_give_distributions_over_legal_moves(name: str) -> None:
    bot = BOTS[name]
    for obs, legal in legal_spots():
        dist = bot.distribution(obs, legal)
        assert set(dist) <= set(legal)
        assert all(p >= 0 for p in dist.values())
        assert sum(dist.values()) == pytest.approx(1.0)


def test_bot_habits_are_exact() -> None:
    for obs, legal in legal_spots():
        never = NeverCallBot().distribution(obs, legal)
        bluff = AlwaysBluffBot().distribution(obs, legal)
        assert never.get(Challenge(), 0.0) == 0.0
        lies = [a for a in legal if isinstance(a, Play) and a.is_lie]
        if lies:
            assert sum(bluff.get(a, 0.0) for a in lies) == pytest.approx(1.0)
        if Decline() in legal:
            assert bluff[Decline()] == pytest.approx(1.0)


def test_sampled_strategy_is_reproducible_and_matches_frequencies() -> None:
    obs, legal = next((o, lg) for o, lg in legal_spots() if len(lg) >= 3)
    sampled = SampledStrategy(RandomAgent(), samples=4000, seed=2)
    dist = sampled.distribution(obs, legal)
    assert dist == sampled.distribution(obs, legal)
    assert all(p == pytest.approx(1 / len(legal), abs=0.03) for p in dist.values())


# --- lazy policy measurement and exploitability --------------------------------------------------


def test_measuring_cfr_reproduces_its_exploitability(tree: GameTree, cfr: PolicyPlayer) -> None:
    measured = measure_policy(tree, PolicyStrategy(cfr))
    full = cfr.table.sigma_for(tree)
    assert strategy_exploitability(tree, measured.sigma).total == pytest.approx(
        exploitability(tree, full), abs=1e-12
    )


def test_a_sharp_bot_is_queried_only_where_it_goes(tree: GameTree) -> None:
    measured = measure_policy(tree, NeverCallBot())
    for seat in (0, 1):
        expected = lazy_query_infosets(tree, measured.sigma, seat)
        assert measured.queried[seat] == expected
    assert sum(measured.queried) < tree.num_infosets


def test_threshold_skips_rare_spots(tree: GameTree, cfr: PolicyPlayer) -> None:
    exact = measure_policy(tree, PolicyStrategy(cfr))
    rough = measure_policy(tree, PolicyStrategy(cfr), eps=0.05)
    assert sum(rough.queried) < sum(exact.queried)


@pytest.mark.parametrize("name", ["never_call", "always_call", "always_bluff"])
def test_habit_bots_are_far_more_exploitable_than_cfr(
    tree: GameTree, cfr_sigma: F64, name: str
) -> None:
    bot = strategy_exploitability(tree, measure_policy(tree, BOTS[name]).sigma)
    assert bot.total > exploitability(tree, cfr_sigma) + 0.1
    assert bot.total == pytest.approx(sum(bot.by_seat) / 2)


# --- duplicate matches ---------------------------------------------------------------------------


def test_duplicate_match_plays_every_deal_from_both_seats(cfr: PolicyPlayer) -> None:
    games = match(cfr, NeverCallBot())
    assert [(g.deal_index, g.seat) for g in games] == [(i, s) for i in range(DEALS) for s in (0, 1)]
    for g in games:
        records = [r for r in g.result.records if r.player == g.seat]
        assert len(g.rows) == len(records)
        assert all(row["seat"] == g.seat and row["infoset"] for row in g.rows)


def test_rows_carry_ground_truth_and_cfr_probabilities(cfr: PolicyPlayer) -> None:
    games = match(cfr, AlwaysBluffBot())
    plays = [r for g in games for r in g.rows if r["phase"] == "play"]
    assert plays
    for row in plays:
        assert sum(p for _, p in row["cfr_probs"]) == pytest.approx(1.0)
        assert row["is_lie"] is not None


# --- metrics -------------------------------------------------------------------------------------


def test_ratio_estimate_is_reproducible_and_brackets_the_value() -> None:
    rng = np.random.default_rng(0)
    deals = np.repeat(np.arange(200), 3)
    num = rng.random(600) < 0.3
    est = ratio_estimate(deals, num.astype(float), np.ones(600), seed=5, resamples=500)
    again = ratio_estimate(deals, num.astype(float), np.ones(600), seed=5, resamples=500)
    assert est == again
    assert est.low < est.value < est.high
    assert est.value == pytest.approx(num.mean())
    assert est.high - est.low < 0.15


def test_situational_regression_recovers_known_slopes() -> None:
    rng = np.random.default_rng(1)
    n = 3000
    pile = rng.integers(0, 4, n).astype(float)
    hand = rng.integers(1, 3, n).astype(float)
    y = 0.05 + 0.1 * pile - 0.2 * hand + rng.normal(0, 0.05, n)
    out = situational(
        np.arange(n) // 3, y, {"pile": pile, "cards_left": hand}, seed=0, resamples=200
    )
    assert out["pile"].value == pytest.approx(0.1, abs=0.01)
    assert out["cards_left"].value == pytest.approx(-0.2, abs=0.01)
    assert out["pile"].low < 0.1 < out["pile"].high


def test_cfr_against_itself_looks_like_cfr(cfr: PolicyPlayer, values: ValueTable) -> None:
    report = evaluate(match(cfr, PolicyStrategy(cfr)), values, seed=0, resamples=300)
    assert abs(report["voluntary_bluff"]["diff"].value) < 0.1
    assert abs(report["call_vs_truth"]["diff"].value) < 0.1
    assert report["ev_loss"]["all"].value < 0.01
    assert report["mistake_rate"].value < 0.02
    assert report["mean_return"].low <= 0 <= report["mean_return"].high


def test_never_call_bot_shows_its_habit_and_its_cost(cfr: PolicyPlayer, values: ValueTable) -> None:
    report = evaluate(match(cfr, NeverCallBot()), values, seed=0, resamples=300)
    calls = report["call_vs_uncertain_lie"]
    assert calls["player"].value == 0.0
    assert calls["diff"].high < 0
    assert report["ev_loss"]["call"].value > 0.05
    assert report["mean_return"].high < 0


def test_zero_stakes_spots_are_not_counted_as_mistakes(
    cfr: PolicyPlayer, values: ValueTable
) -> None:
    report = evaluate(match(cfr, NeverCallBot()), values, seed=0, resamples=100)
    assert report["counts"]["zero_stakes"] > 0
    assert (
        report["counts"]["valued"] + report["counts"]["zero_stakes"] + report["counts"]["unvalued"]
        == report["counts"]["decisions"]
    )


def test_evaluate_needs_paired_deals(cfr: PolicyPlayer, values: ValueTable) -> None:
    games = match(cfr, NeverCallBot())[:-1]
    report = evaluate(games, values, seed=0, resamples=50)
    assert report["counts"]["paired_deals"] == DEALS - 1


# --- the eval command ----------------------------------------------------------------------------


def test_a_paired_difference_is_the_difference_of_mean_returns(cfr: PolicyPlayer) -> None:
    never, always = match(cfr, NeverCallBot()), match(cfr, AlwaysBluffBot())
    result = paired_differences({"never": never, "bluff": always}, seed=0, resamples=200)
    diff = result["never minus bluff"]["mean_return"]
    mean = np.mean([g.player_return for g in never]) - np.mean([g.player_return for g in always])
    assert (result["never minus bluff"]["a"], result["never minus bluff"]["b"]) == (
        "never",
        "bluff",
    )
    assert diff.value == pytest.approx(mean)
    assert diff.low <= diff.value <= diff.high
    assert diff.n == DEALS


def test_a_paired_difference_is_tighter_than_the_two_intervals_suggest(cfr: PolicyPlayer) -> None:
    """Both players face the same deals, so the luck of the cards largely cancels."""
    a, b = match(cfr, NeverCallBot()), match(cfr, NeverCallBot(), seed=0)
    diff = paired_differences({"a": a, "b": b}, seed=0, resamples=200)["a minus b"]["mean_return"]
    assert diff.value == 0.0
    assert diff.high - diff.low == 0.0, "identical play on identical deals: no difference at all"


def test_players_on_different_deals_are_not_paired(cfr: PolicyPlayer) -> None:
    a, b = match(cfr, NeverCallBot()), match(cfr, NeverCallBot())[:-2]
    with pytest.raises(ValueError, match="same deals"):
        paired_differences({"a": a, "b": b}, seed=0, resamples=50)


def test_run_eval_is_reproducible_and_renders(
    tree: GameTree, cfr: PolicyPlayer, tmp_path: Path
) -> None:
    policy = tmp_path / "policy.npz"
    cfr.table.save(policy)
    tree.save(tmp_path / f"tree_mini6_cap{SMALL.max_turns}.npz")
    config = EvalConfig(
        name="small",
        game={"config": "mini6", "max_turns": SMALL.max_turns},  # type: ignore[arg-type]
        policy=policy,
        tree_cache=tmp_path,
        deals=40,
        resamples=100,
        players=(  # type: ignore[arg-type]
            {"name": "cfr", "kind": "cfr"},
            {"name": "never_call", "kind": "bot", "bot": "never_call"},
        ),
    )
    first = run_eval(config, seed=3)
    again = run_eval(config, seed=3)
    assert first["players"] == again["players"]
    assert first["players"]["cfr"]["exploitability"]["total"] < 0.01
    assert first["players"]["never_call"]["exploitability"]["total"] > 0.1
    text = render(first, "cmd")
    assert "| never_call |" in text
    assert "Calls a lie it can't disprove: never_call" in text
    assert first["paired_differences"] == {}, (
        "CFR is left out: its difference is the other's return"
    )


def test_eval_config_rejects_unknown_bots_and_duplicate_names(tmp_path: Path) -> None:
    base = {"name": "x", "policy": tmp_path / "p.npz", "deals": 10}
    with pytest.raises(ValueError, match="bot must be one of"):
        EvalConfig.model_validate(base | {"players": [{"name": "a", "kind": "bot", "bot": "nope"}]})
    with pytest.raises(ValueError, match="unique"):
        EvalConfig.model_validate(
            base | {"players": [{"name": "a", "kind": "cfr"}, {"name": "a", "kind": "cfr"}]}
        )


def write_run(games: list[MatchGame], run_dir: Path) -> None:
    """A run directory in the format ``scripts/run_llm_match.py`` writes."""
    import json

    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({"settings": {"rules": SMALL.model_dump()}}))
    with (run_dir / "games.jsonl").open("w") as gl, (run_dir / "decisions.jsonl").open("w") as dl:
        for g in games:
            gl.write(
                json.dumps(
                    {"deal": g.deal_index, "llm_seat": g.seat, "returns": list(g.result.returns)}
                )
                + "\n"
            )
            for row in g.rows:
                dl.write(json.dumps({"deal": g.deal_index, **row}) + "\n")


def test_a_recorded_run_scores_exactly_like_the_games_it_came_from(
    cfr: PolicyPlayer, values: ValueTable, tmp_path: Path
) -> None:
    games = match(cfr, AlwaysBluffBot())
    write_run(games, tmp_path / "run")
    loaded = load_llm_run(tmp_path / "run", SMALL)
    assert [(g.deal_index, g.seat, g.player_return) for g in loaded] == [
        (g.deal_index, g.seat, g.player_return) for g in games
    ]
    assert to_jsonable(evaluate(loaded, values, seed=1, resamples=100)) == to_jsonable(
        evaluate(games, values, seed=1, resamples=100)
    )


def test_a_recorded_run_with_other_rules_is_refused(cfr: PolicyPlayer, tmp_path: Path) -> None:
    write_run(match(cfr, NeverCallBot())[:2], tmp_path / "run")
    with pytest.raises(ValueError, match="different rules"):
        load_llm_run(tmp_path / "run", get_config("mini6", max_turns=6))


def test_a_recorded_run_is_cut_to_the_first_deals_asked_for(
    cfr: PolicyPlayer, tmp_path: Path
) -> None:
    """Runs of different lengths share their first deals (one seeded deal sequence), so two runs
    are compared on the same deals only if both are cut to the config's count."""
    games = match(cfr, NeverCallBot())
    write_run(games, tmp_path / "run")
    loaded = load_llm_run(tmp_path / "run", SMALL, deals=7)
    assert sorted((g.deal_index, g.seat) for g in loaded) == [
        (d, s) for d in range(7) for s in (0, 1)
    ]
    assert len(load_llm_run(tmp_path / "run", SMALL)) == len(games), "no limit: every game"


def test_a_recorded_run_with_too_few_deals_is_refused(cfr: PolicyPlayer, tmp_path: Path) -> None:
    write_run(match(cfr, NeverCallBot())[:6], tmp_path / "run")  # 3 deals, both seats
    with pytest.raises(ValueError, match="has 3 complete deals; the config asks for 5"):
        load_llm_run(tmp_path / "run", SMALL, deals=5)


def test_run_eval_scores_a_recorded_run_without_exploitability(
    tree: GameTree, cfr: PolicyPlayer, tmp_path: Path
) -> None:
    write_run(match(cfr, NeverCallBot()), tmp_path / "run")
    cfr.table.save(tmp_path / "policy.npz")
    tree.save(tmp_path / f"tree_mini6_cap{SMALL.max_turns}.npz")
    config = EvalConfig.model_validate(
        {
            "name": "rec",
            "game": {"config": "mini6", "max_turns": SMALL.max_turns},
            "policy": tmp_path / "policy.npz",
            "tree_cache": tmp_path,
            "deals": 10,
            "resamples": 100,
            "players": [{"name": "llm", "kind": "llm_run", "run": tmp_path / "run"}],
        }
    )
    result = run_eval(config, seed=0)
    assert result["players"]["llm"]["exploitability"] is None
    assert result["players"]["llm"]["counts"]["paired_deals"] == 10, "the config's first 10 deals"
    assert "not measured" in render(result, "cmd")


def test_run_eval_pairs_every_two_players_but_cfr(
    tree: GameTree, cfr: PolicyPlayer, tmp_path: Path
) -> None:
    write_run(match(cfr, NeverCallBot()), tmp_path / "run")
    cfr.table.save(tmp_path / "policy.npz")
    tree.save(tmp_path / f"tree_mini6_cap{SMALL.max_turns}.npz")
    config = EvalConfig.model_validate(
        {
            "name": "pairs",
            "game": {"config": "mini6", "max_turns": SMALL.max_turns},
            "policy": tmp_path / "policy.npz",
            "tree_cache": tmp_path,
            "deals": 10,
            "resamples": 100,
            "players": [
                {"name": "llm", "kind": "llm_run", "run": tmp_path / "run"},
                {"name": "cfr", "kind": "cfr"},
                {"name": "bluffer", "kind": "bot", "bot": "always_bluff"},
            ],
        }
    )
    result = run_eval(config, seed=0)
    assert list(result["paired_differences"]) == ["llm minus bluffer"]
    diff = result["paired_differences"]["llm minus bluffer"]["mean_return"]
    llm, bluffer = (result["players"][n]["mean_return"]["value"] for n in ("llm", "bluffer"))
    assert diff["value"] == pytest.approx(llm - bluffer)
    assert "| llm minus bluffer |" in render(result, "cmd")
