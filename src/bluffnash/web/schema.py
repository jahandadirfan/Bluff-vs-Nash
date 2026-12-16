"""What Glass Mind Bluff sends to the browser and accepts from it (D33). Pydantic models, so the
API validates input and documents itself."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Move(_Frozen):
    """A move you make: a play (``cards`` as counts per rank, and ``claim``), a call, or a pass."""

    kind: Literal["play", "call", "pass"]
    cards: tuple[int, ...] | None = None
    claim: int | None = None


class Step(_Frozen):
    """One move as everyone at the table saw it."""

    turn: int
    seat: int
    kind: Literal["play", "call", "pass"]
    text: str
    count: int = 0
    claim: int | None = None
    p_lie: float | None = None
    """The Oracle's bluff chance for this play, from your seat (None for your own plays)."""
    revealed: tuple[int, ...] | None = None
    lie: bool | None = None
    taker: int | None = None
    set_aside: bool = False
    finished: tuple[int, ...] = ()


class SeatView(_Frozen):
    seat: int
    name: str
    title: str
    blurb: str
    cards: int
    place: int | None


class LastView(_Frozen):
    seat: int
    count: int
    claim: int


class OptionView(_Frozen):
    label: str
    honest: bool | None
    move: Move
    value: float
    nash: float
    mix: float


class AdviceView(_Frozen):
    options: tuple[OptionView, ...]
    best: str
    pick: Move
    pick_label: str
    weight: float
    risk: float


class View(_Frozen):
    """Everything on your screen. Built only from your seat's knowledge."""

    players: int
    you: int
    shark: int
    seats: tuple[SeatView, ...]
    rank_names: tuple[str, ...]
    current: int
    round_rank: int | None
    last: LastView | None
    pile: int
    set_aside: int
    turn: int
    over: bool
    hand: list[int]
    heat: list[list[float]]
    """The Oracle's estimate of every hand: expected cards of each rank per seat. Yours is exact."""
    p_lie: float | None
    certain: bool
    """The bluff chance on the table is certain from counting alone."""
    dial: float
    advice: AdviceView | None
    feed: tuple[Step, ...]


class XPlay(_Frozen):
    turn: int
    seat: int
    count: int
    claim: int
    cards: tuple[int, ...]
    lie: bool
    oracle: float | None
    shark: float | None
    """Shark's bluff chance for this play from its own seat (None for its own plays)."""
    caller: int | None


class XSeat(_Frozen):
    seat: int
    name: str
    plays: int
    lies: int
    lies_caught: int
    calls: int
    calls_right: int
    place: int


class XRay(_Frozen):
    plays: tuple[XPlay, ...]
    seats: tuple[XSeat, ...]
    places: tuple[int, ...]
    dealt: tuple[tuple[int, ...], ...]


class NewGame(_Frozen):
    players: int = Field(default=4, ge=3, le=6)
    seed: int | None = Field(default=None, ge=0)
    dial: float = Field(default=0.5, ge=0.0, le=1.0)


class DialIn(_Frozen):
    dial: float = Field(ge=0.0, le=1.0)
