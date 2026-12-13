"""Ground-truth labels and observations."""

from dataclasses import replace

import numpy as np

from bluffnash.engine.actions import CHALLENGE, DECLINE, PASS, Play
from bluffnash.engine.config import MINI8, RulesConfig
from bluffnash.engine.labels import label_decision
from bluffnash.engine.observation import observe
from bluffnash.engine.state import apply, new_game

A, TWO = 0, 1


def start(p0: tuple[int, ...], p1: tuple[int, ...], dead: tuple[int, ...]):  # type: ignore[no-untyped-def]
    return new_game(MINI8, hands=(p0, p1), dead=dead)


def test_voluntary_bluff_is_lie_not_forced() -> None:
    s = start((2, 1, 0, 0), (0, 1, 1, 1), (0, 0, 1, 1))
    rec = label_decision(s, Play((0, 1, 0, 0), A))
    assert rec.is_lie is True
    assert rec.forced is False
    assert rec.claim == A
    assert rec.claim_size == 1


def test_truthful_play_labels() -> None:
    s = start((2, 1, 0, 0), (0, 1, 1, 1), (0, 0, 1, 1))
    rec = label_decision(s, Play((2, 0, 0, 0), A))
    assert rec.is_lie is False
    assert rec.forced is False


def test_forced_bluff_when_no_card_of_required_rank() -> None:
    s = start((0, 1, 1, 1), (2, 1, 0, 0), (0, 0, 1, 1))
    rec = label_decision(s, Play((0, 1, 0, 0), A))
    assert rec.is_lie is True
    assert rec.forced is True


def test_challenge_decision_labels_certain_lie_from_own_hand() -> None:
    s = start((0, 1, 1, 1), (2, 1, 0, 0), (0, 0, 1, 1))
    s = apply(s, Play((0, 1, 0, 0), A))
    rec = label_decision(s, CHALLENGE)
    assert rec.claim_was_lie is True
    assert rec.certain_lie is True  # p1 holds both Aces
    assert rec.is_lie is None


def test_challenge_decision_not_certain_when_claim_is_possible() -> None:
    s = start((2, 1, 0, 0), (0, 1, 1, 1), (0, 0, 1, 1))
    s = apply(s, Play((0, 1, 0, 0), A))
    rec = label_decision(s, DECLINE)
    assert rec.claim_was_lie is True
    assert rec.certain_lie is False


def test_same_rank_bluff_is_not_forced_when_pass_is_available() -> None:
    cfg = RulesConfig(num_players=3, num_ranks=3, num_suits=2, hand_size=2, min_play=1,
                      max_play=2, claim_mode="same_rank")  # fmt: skip
    s = new_game(cfg, hands=((2, 0, 0), (0, 2, 0), (0, 0, 2)), dead=(0, 0, 0))
    s = apply(apply(apply(s, Play((1, 0, 0), 2)), DECLINE), DECLINE)
    rec = label_decision(s, Play((0, 1, 0), 2))  # p1 has no 3s but could pass
    assert rec.is_lie is True
    assert rec.forced is False
    assert label_decision(s, PASS).is_lie is None


def test_observation_shows_own_hand_and_hides_opponent_cards() -> None:
    s = start((2, 1, 0, 0), (0, 1, 1, 1), (0, 0, 1, 1))
    s = apply(s, Play((0, 1, 0, 0), A))
    obs = observe(s, 1)
    assert obs.hand == (0, 1, 1, 1)
    assert obs.hand_sizes == (2, 3)
    assert obs.pile_size == 1
    assert obs.pending is not None
    assert (obs.pending.claimer, obs.pending.count, obs.pending.claim) == (0, 1, A)
    assert not hasattr(obs.pending, "cards")


def test_observation_identical_when_only_hidden_cards_differ() -> None:
    s = start((2, 1, 0, 0), (0, 1, 1, 1), (0, 0, 1, 1))
    s = apply(s, Play((0, 1, 0, 0), A))
    # Swap a 3 between p1's hand and the dead cards' 4: p0 cannot tell the difference.
    alt = replace(s, hands=(s.hands[0], (0, 1, 0, 2)), dead=(0, 0, 2, 0))
    assert observe(s, 0) == observe(alt, 0)
    assert observe(s, 1) != observe(alt, 1)


def test_situation_labels_agree_with_label_decision() -> None:
    from bluffnash.engine.labels import situation_labels
    from bluffnash.engine.state import legal_actions, new_random_game

    rng = np.random.default_rng(11)
    for _ in range(50):
        s = new_random_game(MINI8, rng)
        while not s.is_terminal:
            legal = legal_actions(s)
            action = legal[int(rng.integers(len(legal)))]
            rec, sit = label_decision(s, action, legal), situation_labels(s, legal)
            assert rec.claim_was_lie == sit.claim_was_lie
            assert rec.certain_lie == sit.certain_lie
            if rec.is_lie is not None:
                assert rec.forced == sit.forced
            s = apply(s, action)
