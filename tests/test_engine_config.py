"""Rule configs: presets match the spec table, and invalid configs are rejected."""

import pytest
from pydantic import ValidationError

from bluffnash.engine.config import MINI6, MINI8, MINI10, RulesConfig, full_config, get_config


@pytest.mark.parametrize(
    ("cfg", "ranks", "hand", "dead", "min_play", "max_play", "cap"),
    [
        (MINI6, 3, 2, 2, 1, 2, 8),
        (MINI8, 4, 3, 2, 1, 2, 10),
        (MINI10, 5, 4, 2, 2, 3, 12),
    ],
)
def test_mini_presets_match_spec(
    cfg: RulesConfig, ranks: int, hand: int, dead: int, min_play: int, max_play: int, cap: int
) -> None:
    assert cfg.num_players == 2
    assert cfg.num_suits == 2
    assert cfg.num_ranks == ranks
    assert cfg.hand_size == hand
    assert cfg.dead_cards == dead
    assert (cfg.min_play, cfg.max_play) == (min_play, max_play)
    assert cfg.max_turns == cap
    assert cfg.claim_mode == "sequence"
    assert cfg.challenge_rights == "any"
    assert cfg.allow_single_final


def test_full_config_defaults() -> None:
    cfg = full_config()
    assert (cfg.num_players, cfg.deck_size, cfg.hand_size, cfg.dead_cards) == (4, 52, 13, 0)
    assert (cfg.min_play, cfg.max_play, cfg.max_turns) == (2, 4, 200)


@pytest.mark.parametrize("players", [2, 3, 4, 5, 6])
def test_full_config_deals_evenly_and_two_player_has_dead_cards(players: int) -> None:
    cfg = full_config(players)
    assert cfg.dead_cards == 52 - players * cfg.hand_size
    assert 0 <= cfg.dead_cards < players or players == 2
    if players == 2:
        assert cfg.dead_cards > 0


def test_two_player_config_without_dead_cards_is_rejected() -> None:
    with pytest.raises(ValidationError, match="dead"):
        RulesConfig(num_players=2, num_ranks=3, num_suits=2, hand_size=3)


def test_overdealt_deck_is_rejected() -> None:
    with pytest.raises(ValidationError, match="deal"):
        RulesConfig(num_players=3, num_ranks=2, num_suits=2, hand_size=2)


def test_min_play_above_max_play_is_rejected() -> None:
    with pytest.raises(ValidationError, match="min_play"):
        RulesConfig(num_players=3, num_ranks=3, num_suits=2, hand_size=2, min_play=3, max_play=2)


def test_get_config_applies_validated_overrides() -> None:
    cfg = get_config("mini8", max_turns=14)
    assert cfg.max_turns == 14
    assert cfg.hand_size == MINI8.hand_size
    with pytest.raises(ValidationError):
        get_config("mini8", hand_size=4)  # 2 x 4 = 8 cards leaves no dead cards


def test_get_config_unknown_name() -> None:
    with pytest.raises(ValueError, match="mini8"):
        get_config("nope")


def test_config_is_immutable() -> None:
    with pytest.raises(ValidationError):
        MINI8.max_turns = 3
