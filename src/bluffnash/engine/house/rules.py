"""House-rules configuration."""

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

FULL_RANKS = 13
FULL_SUITS = 4


class HouseRules(BaseModel):
    """Every switch of the house rules (D26). Immutable; validated on construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "house"
    num_players: int = Field(ge=2, le=7)
    num_ranks: int = Field(default=FULL_RANKS, ge=1, le=FULL_RANKS)
    num_suits: int = Field(default=FULL_SUITS, ge=1, le=8)
    lead_min: int = Field(default=2, ge=1)
    """Fewest cards that start a stack. A player holding fewer cannot lead, unless no one can."""
    lead_max: int = Field(default=4, ge=1)
    add_min: int = Field(default=1, ge=1)
    """Fewest cards added to an existing stack ("one more")."""
    add_max: int = Field(default=4, ge=1)
    max_turns: int = Field(default=3000, ge=1)
    """Safety cap for bot games. At the cap, players still in are placed by cards left."""

    @property
    def deck_size(self) -> int:
        return self.num_ranks * self.num_suits

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.lead_min > self.lead_max or self.add_min > self.add_max:
            raise ValueError("play size minimum exceeds maximum")
        if self.deck_size < self.num_players:
            raise ValueError(f"a {self.deck_size}-card deck cannot deal {self.num_players} hands")
        return self


def house_config(num_players: int, **overrides: Any) -> HouseRules:
    """The table game: full 52-card deck, every card dealt."""
    return HouseRules.model_validate({"num_players": num_players} | overrides)
