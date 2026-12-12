"""Rule configuration: one validated model covers the full game and every MiniBluff variant."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ClaimMode = Literal["sequence", "same_rank"]
ChallengeRights = Literal["any", "next_only"]


class RulesConfig(BaseModel):
    """Every rule switch from the spec. Immutable; validated on construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "custom"
    num_players: int = Field(default=4, ge=2, le=6)
    num_ranks: int = Field(default=13, ge=1, le=13)
    num_suits: int = Field(default=4, ge=1, le=8)
    hand_size: int = Field(ge=1)
    min_play: int = Field(default=2, ge=1)
    max_play: int = Field(default=4, ge=1)
    claim_mode: ClaimMode = "sequence"
    allow_single_final: bool = True
    """On: a hand smaller than ``min_play`` may be played out whole (the spec's "last card plays
    alone"). Off: a player with fewer than ``min_play`` cards can only pass."""
    challenge_rights: ChallengeRights = "any"
    max_turns: int = Field(default=200, ge=1)

    @property
    def deck_size(self) -> int:
        return self.num_ranks * self.num_suits

    @property
    def dead_cards(self) -> int:
        return self.deck_size - self.num_players * self.hand_size

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.min_play > self.max_play:
            raise ValueError(f"min_play ({self.min_play}) exceeds max_play ({self.max_play})")
        if self.dead_cards < 0:
            raise ValueError(
                f"a {self.deck_size}-card deck cannot deal {self.num_players} hands of "
                f"{self.hand_size}"
            )
        if self.num_players == 2 and self.dead_cards == 0:
            raise ValueError(
                "two-player configs need dead cards > 0, otherwise each player knows the "
                "opponent's whole hand"
            )
        return self


def full_config(num_players: int = 4, **overrides: Any) -> RulesConfig:
    """The full 52-card game, dealt evenly; two players get 2 dead cards (see spec)."""
    dead_min = 2 if num_players == 2 else 0
    base: dict[str, Any] = {
        "name": "full",
        "num_players": num_players,
        "num_ranks": 13,
        "num_suits": 4,
        "hand_size": (52 - dead_min) // num_players,
    }
    return RulesConfig.model_validate(base | overrides)


def _mini(name: str, ranks: int, hand: int, plays: tuple[int, int], cap: int) -> RulesConfig:
    return RulesConfig(
        name=name,
        num_players=2,
        num_ranks=ranks,
        num_suits=2,
        hand_size=hand,
        min_play=plays[0],
        max_play=plays[1],
        max_turns=cap,
    )


MINI6 = _mini("mini6", ranks=3, hand=2, plays=(1, 2), cap=8)
MINI8 = _mini("mini8", ranks=4, hand=3, plays=(1, 2), cap=10)
MINI10 = _mini("mini10", ranks=5, hand=4, plays=(2, 3), cap=12)

PRESETS: dict[str, RulesConfig] = {c.name: c for c in (MINI6, MINI8, MINI10)}


def get_config(name: str, **overrides: Any) -> RulesConfig:
    """A preset by name (``full``, ``mini6``, ``mini8``, ``mini10``) with validated overrides."""
    if name == "full":
        return full_config(**overrides)
    if name not in PRESETS:
        raise ValueError(f"unknown config {name!r}; choose from full, {', '.join(PRESETS)}")
    return RulesConfig.model_validate(PRESETS[name].model_dump() | overrides)
