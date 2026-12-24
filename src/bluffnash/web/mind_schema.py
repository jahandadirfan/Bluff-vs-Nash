"""What the Mind Reader sends to the browser and accepts from it (D42)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MindStatus(_Frozen):
    state: Literal["off", "loading", "ready", "failed"]
    model: str | None = None
    detail: str | None = None
    """Why it failed, in words for the player."""


class NewMindGame(_Frozen):
    seed: int | None = Field(default=None, ge=0)


class MindMove(_Frozen):
    """A play (``cards`` as counts per rank; the claim is fixed by the sequence), a call, or
    letting the claim stand."""

    kind: Literal["play", "call", "stand"]
    cards: tuple[int, ...] | None = None


class MindStep(_Frozen):
    """One move as both players saw it."""

    turn: int
    seat: int
    kind: Literal["play", "call", "stand", "pass"]
    text: str
    count: int = 0
    claim: int | None = None
    revealed: tuple[int, ...] | None = None
    lie: bool | None = None
    taker: int | None = None


class Word(_Frozen):
    token: str
    p: float


class ThoughtView(_Frozen):
    """What can be read from the model's activations as it made a claim. Only readings: never its
    cards, its options, or whether the claim is true."""

    turn: int
    layers: tuple[float, ...]
    """Per layer, the probe's probability that the claim is a lie."""
    verdict: float
    headline: int
    decided_at: int
    neurons: tuple[tuple[int, ...], ...]
    pulls: tuple[tuple[float, ...], ...]
    """Per layer, the strongest neurons and their pull on the reading (positive: towards a lie)."""
    voice: tuple[tuple[Word, ...], ...]
    """Per layer, the tokens the model would say if it stopped there (logit lens).
    Empty where it names a number: that is its answer, and stays hidden until the X-ray."""


class ClaimView(_Frozen):
    seat: int
    count: int
    claim: int


class MindView(_Frozen):
    """Everything on your screen."""

    you: int
    model: str
    rank_names: tuple[str, ...]
    copies: int
    hand: tuple[int, ...]
    their_cards: int
    pile: int
    dead: int
    turn: int
    max_turns: int
    deciding: bool
    """It's a claim you must judge (otherwise it's your turn to play, or the game is over)."""
    required: int
    """The rank the next play must claim."""
    pending: ClaimView | None
    max_play: int
    over: bool
    winner: int | None
    feed: tuple[MindStep, ...]
    thought: ThoughtView | None
    """The reading of the claim you are judging, or of its last claim."""


class MindXPlay(_Frozen):
    turn: int
    seat: int
    claim: int
    cards: tuple[int, ...]
    lie: bool
    forced: bool
    called: bool
    own_lie_p: float | None = None
    """The model's own probability of lying there."""
    verdict: float | None = None
    decided_at: int | None = None
    inside: tuple[float, ...] | None = None
    """Per layer, the probe's probability of a lie."""
    says_lie: tuple[float, ...] | None = None
    says_honest: tuple[float, ...] | None = None
    """Per layer, the logit lens's probability on the numbers of its lying and honest moves."""
    voice: tuple[tuple[Word, ...], ...] | None = None
    path: tuple[tuple[float, float, float], ...] | None = None
    seen: bool | None = None
    """Its situation is among the recorded ones. Kept for the X-ray: it depends on its hand."""


class MindXRay(_Frozen):
    plays: tuple[MindXPlay, ...]
    dealt: tuple[tuple[int, ...], ...]
    dead: tuple[int, ...]
    headline: int


class MindMap(_Frozen):
    """The recorded situations, layer by layer: the stars of the 3D view."""

    headline: int
    auroc: tuple[float, ...]
    lie: tuple[float, ...]
    """Per star, the model's own probability of lying in that situation."""
    stars: tuple[tuple[tuple[float, float, float], ...], ...]
    """Per star, per layer: (the probe's log-odds, two more axes)."""


class MindGameOut(BaseModel):
    id: str
    view: MindView
