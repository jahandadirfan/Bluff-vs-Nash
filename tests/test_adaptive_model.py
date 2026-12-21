"""The opponent model: what it may see, how it fits, and how it becomes a full strategy."""

from typing import Literal

import numpy as np
import pytest

from bluffnash.adaptive.adapter import RecordingAgent
from bluffnash.adaptive.features import InfosetFeatures, infoset_features
from bluffnash.adaptive.model import (
    ModelFitter,
    ModelSettings,
    Offsets,
    OpponentModel,
    Sighting,
    call_bucket,
    lie_bucket,
    observe_game,
)
from bluffnash.engine.actions import Challenge
from bluffnash.engine.config import get_config
from bluffnash.engine.play import Agent, play_game
from bluffnash.engine.state import Phase
from bluffnash.eval.exploit import measure_policy
from bluffnash.eval.match import duplicate_deals
from bluffnash.eval.strategies import BOTS
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.solvers.best_response import reaches
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import F64, GameTree, build_tree

SMALL = get_config("mini6", max_turns=4)
NO_DECAY = ModelSettings(prior_scale=0.5, decay=0.999999)


@pytest.fixture(scope="module")
def tree() -> GameTree:
    return build_tree(SMALL)


@pytest.fixture(scope="module")
def nash(tree: GameTree) -> F64:
    solver = CFRPlus(tree)
    solver.iterate(300)
    return solver.average_policy()


@pytest.fixture(scope="module")
def feats(tree: GameTree) -> InfosetFeatures:
    return infoset_features(tree)


@pytest.fixture(scope="module")
def fitter(tree: GameTree, nash: F64, feats: InfosetFeatures) -> ModelFitter:
    return ModelFitter(tree, nash, feats)


def player(tree: GameTree, sigma: F64) -> PolicyPlayer:
    return PolicyPlayer(PolicyTable.from_tree(tree, sigma))


def collect(tree: GameTree, me: F64, opp: F64, deals: int) -> OpponentModel:
    """Play ``deals`` duplicate deals between ``me`` (recording) and ``opp``; return the model."""
    mine, theirs = player(tree, me), player(tree, opp)
    model = OpponentModel(NO_DECAY)
    for index, start in enumerate(duplicate_deals(SMALL, deals, seed=3)):
        for seat in (0, 1):
            agent = RecordingAgent(mine)
            agents: list[Agent] = [theirs, theirs]
            agents[seat] = agent
            rng = np.random.default_rng([4, index, seat])
            result = play_game(SMALL, agents, rng, initial_state=start)
            model = model.updated(observe_game(result.records, seat, agent.moves))
    return model


def test_a_claim_is_judged_only_when_the_exploiter_called_it(tree: GameTree, nash: F64) -> None:
    cfr = player(tree, nash)
    lies = calls = 0
    for seed in range(40):
        me = RecordingAgent(cfr)
        result = play_game(SMALL, [me, cfr], np.random.default_rng(seed))
        seen = observe_game(result.records, 0, me.moves)
        mine = [r for r in result.records if r.player == 0 and r.phase is Phase.CHALLENGE]
        called = [r for r in mine if isinstance(r.action, Challenge)]
        judged = [s for s in seen if s.kind == "lie"]
        assert [s.outcome for s in judged] == [bool(r.claim_was_lie) for r in called]
        theirs = [r for r in result.records if r.player == 1 and r.phase is Phase.CHALLENGE]
        answered = [s for s in seen if s.kind == "call"]
        assert [s.outcome for s in answered] == [isinstance(r.action, Challenge) for r in theirs]
        assert all(s.seat == 1 for s in seen)
        lies += len(judged)
        calls += len(answered)
    assert lies > 0
    assert calls > 0


def test_moves_out_of_step_with_the_record_are_refused(tree: GameTree, nash: F64) -> None:
    cfr = player(tree, nash)
    me = RecordingAgent(cfr)
    result = play_game(SMALL, [me, cfr], np.random.default_rng(0))
    with pytest.raises(ValueError, match="more exploiter moves"):
        observe_game(result.records, 0, [*me.moves, me.moves[0]])


def test_record_buckets_match_tree_buckets(
    tree: GameTree, nash: F64, feats: InfosetFeatures
) -> None:
    """Buckets are read from game records and from the tree: they must agree."""
    index = {k: i for i, k in enumerate(tree.infoset_keys)}
    cfr = player(tree, nash)
    for seed in range(40):
        a, b = RecordingAgent(cfr), RecordingAgent(cfr)
        result = play_game(SMALL, [a, b], np.random.default_rng(seed))
        keys = iter(a.moves), iter(b.moves)
        for rec in result.records:
            i = index[next(keys[rec.player])[0]]
            assert feats.pile[i] == rec.pile_size
            assert feats.own_cards[i] == rec.hand_sizes[rec.player]
            if rec.phase is Phase.CHALLENGE:
                assert call_bucket(feats.pile[i]) == call_bucket(rec.pile_size)
            else:
                own = rec.hand_sizes[rec.player]
                assert lie_bucket(feats.pile[i], feats.own_cards[i]) == lie_bucket(
                    rec.pile_size, own
                )


def test_with_no_evidence_the_model_is_the_equilibrium(fitter: ModelFitter, nash: F64) -> None:
    offsets = fitter.fit(OpponentModel(NO_DECAY), reference=nash)
    assert not offsets.lie.any()
    assert not offsets.call.any()
    assert np.allclose(fitter.policy(offsets), nash, atol=1e-9)


def test_tilted_strategies_are_distributions(tree: GameTree, fitter: ModelFitter) -> None:
    sigma = fitter.policy(Offsets(np.full((2, 4), -3.0), np.full((2, 3), 2.0)))
    assert np.allclose(np.bincount(tree.pair_infoset, sigma, minlength=tree.num_infosets), 1.0)
    assert (sigma >= 0).all()


def assert_rates_close(fitter: ModelFitter, offsets: Offsets, nash: F64, tol: float) -> None:
    """Offsets can wander where the equilibrium's probability is near 0 or 1 (the data barely
    constrain them there); the rates they imply are what matter."""
    learned = fitter.policy(offsets)
    kinds: tuple[Literal["lie", "call"], ...] = ("lie", "call")
    for kind in kinds:
        a, b = fitter.rates(learned, kind), fitter.rates(nash, kind)
        assert np.nanmax(np.abs(a - b)) < tol, kind


def test_data_from_the_equilibrium_gives_back_the_equilibrium(
    tree: GameTree, nash: F64, fitter: ModelFitter
) -> None:
    offsets = fitter.fit(collect(tree, nash, nash, deals=300), reference=nash)
    assert_rates_close(fitter, offsets, nash, tol=0.1)


def lie_probability_given_view(tree: GameTree, opponent: F64) -> F64:
    """Per call-decision information set: P(the pending claim is a lie | what the decider knows),
    with the opponent playing ``opponent`` (0 elsewhere)."""
    r = reaches(tree, opponent)
    nodes = np.nonzero(tree.node_phase == 1)[0]
    other = np.where(tree.player[nodes] == 0, r[1][nodes], r[0][nodes])
    w = tree.chance[nodes] * other
    n = tree.num_infosets
    total = np.bincount(tree.infoset[nodes], w, minlength=n)
    lie = np.bincount(tree.infoset[nodes], w * tree.node_claim_lie[nodes], minlength=n)
    out: F64 = np.where(total > 0, lie / np.where(total > 0, total, 1.0), 0.0)
    return out


def test_a_selective_caller_still_learns_the_true_lie_rates(
    tree: GameTree, nash: F64, fitter: ModelFitter
) -> None:
    """This exploiter calls almost only where lies are likely, so the claims it sees flipped are
    lie-heavy. Scored given what it knew, they must still say "lies like the equilibrium".
    (The earlier capped-reweighting model failed this kind of case: D37.)"""
    call = np.where(lie_probability_given_view(tree, nash) > 0.5, 1.0, 0.05)
    at_call = np.isin(tree.pair_infoset, tree.pair_infoset[tree.pair_is_challenge])
    picky = np.where(
        tree.pair_is_challenge,
        call[tree.pair_infoset],
        np.where(at_call, 1.0 - call[tree.pair_infoset], nash),
    )
    model = collect(tree, picky, nash, deals=300)
    revealed = [s.outcome for _, s in model.sightings if s.kind == "lie"]
    assert np.mean(revealed) > 0.7, "the claims it sees flipped are mostly lies"
    assert_rates_close(fitter, fitter.fit(model, reference=nash), nash, tol=0.1)


def test_an_always_caller_is_seen_as_one(tree: GameTree, nash: F64, fitter: ModelFitter) -> None:
    always = measure_policy(tree, BOTS["always_call"]).sigma
    offsets = fitter.fit(collect(tree, nash, always, deals=100), reference=nash)
    assert offsets.call.min() > 0.0
    learned, prior = fitter.rates(fitter.policy(offsets), "call"), fitter.rates(nash, "call")
    assert np.nanmin(learned) > 0.9
    assert np.nanmin(learned - prior) > 0.0


def test_an_honest_player_is_seen_as_one(tree: GameTree, nash: F64, fitter: ModelFitter) -> None:
    honest = measure_policy(tree, BOTS["always_call"]).sigma  # it never lies when it can avoid it
    offsets = fitter.fit(collect(tree, nash, honest, deals=200), reference=nash)
    seen = offsets.lie != 0
    assert seen.any()
    assert (offsets.lie[seen] < 0).all()
    learned, prior = fitter.rates(fitter.policy(offsets), "lie"), fitter.rates(nash, "lie")
    assert (learned[seen] <= prior[seen] + 1e-9).all()


def test_old_sightings_fade_and_drop(tree: GameTree) -> None:
    sighting = Sighting("call", 1, tree.infoset_keys[0], None, True)
    model = OpponentModel(ModelSettings(decay=0.5, min_weight=0.1))
    model = model.updated([sighting, sighting])
    assert model.evidence(1) == pytest.approx(2.0)
    assert model.evidence(0) == 0.0
    model = model.updated([])
    assert model.evidence(1) == pytest.approx(1.0)
    for _ in range(5):
        model = model.updated([])
    assert model.sightings == ()
    assert model.games == 7
