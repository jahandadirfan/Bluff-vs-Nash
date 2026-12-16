"""Card counting on full games: the belief, fed one seat's view of a simulated game, keeps every
particle consistent with the facts after every move. Against a bot that plays exactly by the
play model, its bluff odds are calibrated: any remaining error is the filter's, not the habits'."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bluffnash.advisor.belief import PlayModel, check_belief, new_belief, p_lie, update
from bluffnash.advisor.tracker import apply, new_tracker
from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Action, Challenge, Pass, Play
from bluffnash.engine.house.bots import RandomBot, ThumbBot
from bluffnash.engine.house.observation import HouseObservation
from bluffnash.engine.house.play import HouseAgent, play_game, replay_states
from bluffnash.engine.house.rules import HouseRules, house_config
from test_advisor_tracker_replay import entry_for

MODEL = PlayModel(stuck_bluff=0.5, able_bluff=0.15, able_pass=0.1)


@dataclass(frozen=True)
class ModelBot:
    """Plays exactly as ``PlayModel`` assumes. Calls are independent of its hand."""

    model: PlayModel = MODEL
    call_rate: float = 0.3

    def act(
        self, obs: HouseObservation, legal: Sequence[Action], rng: np.random.Generator
    ) -> Action:
        if any(isinstance(a, Challenge) for a in legal) and rng.random() < self.call_rate:
            return Challenge()
        plays = [a for a in legal if isinstance(a, Play)]
        if not plays:
            return PASS
        k = int(rng.choice(sorted({a.size for a in plays})))
        hand = obs.hand
        if obs.round_rank is None:
            options = [r for r in range(len(hand)) if hand[r] >= k]
            if options and rng.random() >= self.model.able_bluff:
                claim = int(rng.choice(options))
                return Play(_n_of(claim, k, len(hand)), claim)
            return Play(_random_draw(hand, k, rng), int(rng.integers(len(hand))))
        claim = obs.round_rank
        can_pass = any(isinstance(a, Pass) for a in legal)
        if hand[claim] >= k:
            if can_pass and rng.random() < self.model.able_pass:
                return PASS
            if rng.random() >= self.model.able_bluff:
                return Play(_n_of(claim, k, len(hand)), claim)
            return Play(_random_draw(hand, k, rng), claim)
        if rng.random() < self.model.stuck_bluff or not can_pass:
            return Play(_random_draw(hand, k, rng), claim)
        return PASS


def _n_of(rank: int, k: int, num_ranks: int) -> C.Counts:
    return C.from_ranks([rank] * k, num_ranks)


def _random_draw(hand: C.Counts, k: int, rng: np.random.Generator) -> C.Counts:
    ranks = rng.permutation(C.to_ranks(hand))[:k]
    return C.from_ranks([int(r) for r in ranks], len(hand))


def follow(
    config: HouseRules, agents: Sequence[HouseAgent], seed: int, me: int, check: bool
) -> Iterator[tuple[float, bool]]:
    """Replay one game through tracker and belief; yield (bluff odds, was a bluff) per claim."""
    result = play_game(config, agents, np.random.default_rng(seed))
    states = list(replay_states(result.log))
    rng = np.random.default_rng(seed + 1)
    tracker = new_tracker(config, me, result.log.first_player, states[0].hands[me])
    belief = new_belief(tracker, rng, 500, MODEL)
    for before, after, action in zip(states, states[1:], result.log.actions, strict=False):
        entry = entry_for(tracker, before, after, action)
        nxt = apply(tracker, entry)
        belief = update(belief, tracker, entry, nxt, rng)
        tracker = nxt
        if check:
            check_belief(belief, tracker)
        if isinstance(action, Play) and before.current_player != me:
            p = p_lie(belief, tracker)
            assert p is not None
            yield p, action.cards[action.claim] != action.size


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.integers(4, 6),
    st.integers(0, 2**31),
    st.sampled_from(["random", "thumb", "model"]),
    st.data(),
)
def test_every_particle_fits_the_facts_after_every_move(
    players: int, seed: int, kind: str, data: st.DataObject
) -> None:
    bots: dict[str, HouseAgent] = {"random": RandomBot(), "thumb": ThumbBot(), "model": ModelBot()}
    bot = bots[kind]
    me = data.draw(st.integers(0, players - 1))
    for p, _ in follow(house_config(players, max_turns=300), [bot] * players, seed, me, check=True):
        assert 0.0 < p < 1.0 or p in (0.0, 1.0)


@pytest.mark.slow
def test_bluff_odds_are_calibrated_when_the_model_is_right() -> None:
    odds, truth = [], []
    for seed in range(40):
        players = 4 + seed % 3
        for p, lie in follow(
            house_config(players), [ModelBot()] * players, seed, seed % players, False
        ):
            odds.append(p)
            truth.append(lie)
    pred, actual = np.array(odds), np.array(truth, dtype=float)
    assert np.mean((pred - actual) ** 2) < 0.6 * np.mean(
        (actual.mean() - actual) ** 2
    )  # well beyond the base rate
    for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
        in_bin = (pred >= lo) & (pred < lo + 0.2 + (lo >= 0.8))
        if in_bin.sum() >= 50:
            assert abs(pred[in_bin].mean() - actual[in_bin].mean()) < 0.08, f"bin {lo:.1f}"
