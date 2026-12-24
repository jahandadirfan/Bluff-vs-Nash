"""The Mind Reader: MiniBluff against a local model, with its activations read as it claims (D42).

You play mini6, the game the model was recorded on, against the model itself: the same prompts, its
moves drawn from its own probabilities. Each claim it makes is read by the lie probes of
``bluffnash.probes.mind``.

**What you may see.** The screen holds your hand, the public history, and the readings. The readings
are the point of the game and do say something about its hand; nothing else does. Its cards, its
legal moves, its probabilities and the truth of its claims stay on the server until the game ends.
So do two readings that would give them away: layers where the logit lens names a move number (the
last ones are the model's real answer), and the map of recorded situations, where a reading could be
matched to its star.
The model sees only its own ``Observation``, as always: it does not know it is being read.

A game is a frozen value, and randomness comes from the seed and the turn, as in
``bluffnash.web.game``. All rules are the engine's.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np

from bluffnash.engine import cards as C
from bluffnash.engine.actions import CHALLENGE, DECLINE, Action, Challenge, Decline, Play
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.events import RevealEvent
from bluffnash.engine.infoset import information_state_from_observation
from bluffnash.engine.labels import label_decision
from bluffnash.engine.observation import observe
from bluffnash.engine.state import GameState, Phase, apply, is_legal, legal_actions, new_random_game
from bluffnash.llm.prompt import decision_prompt, rules_prompt
from bluffnash.probes.mind import MindAtlas, Reading, read
from bluffnash.web.game import GameError
from bluffnash.web.mind_schema import (
    ClaimView,
    MindMap,
    MindMove,
    MindStep,
    MindView,
    MindXPlay,
    MindXRay,
    ThoughtView,
    Word,
)

if TYPE_CHECKING:  # the chooser imports torch, which only a loaded model needs
    from bluffnash.probes.chooser import F16, Lens, Scored

NEURONS = 24
"""Neurons shown per layer."""


class MindModel(Protocol):
    """The part of ``Chooser`` the game uses."""

    def score(self, system: str, user: str, num_options: int) -> "Scored": ...

    def lens(self, hidden: "F16", num_options: int, top: int = 3) -> "Lens": ...


@dataclass(frozen=True)
class Mind:
    name: str
    model: MindModel
    atlas: MindAtlas
    rules: RulesConfig


@dataclass(frozen=True)
class Thought:
    """Private: one claim of the model's, with everything known about it."""

    reading: Reading
    lens: "Lens"
    lying: tuple[bool, ...]
    """Per legal move, whether it was a lie."""
    probs: tuple[float, ...]


@dataclass(frozen=True)
class MindPlay:
    turn: int
    seat: int
    play: Play
    forced: bool
    thought: Thought | None
    called: bool = False


@dataclass(frozen=True)
class MindGame:
    seed: int
    you: int
    dealt: GameState
    state: GameState
    feed: tuple[MindStep, ...] = ()
    plays: tuple[MindPlay, ...] = ()


# --- playing ------------------------------------------------------------------------------------


def new_mind_game(mind: Mind, seed: int) -> MindGame:
    """Deal, toss for who starts, and let the model play if it goes first."""
    rng = np.random.default_rng([seed, 0])
    dealt = new_random_game(mind.rules, rng)
    return let_it_play(mind, MindGame(seed, int(rng.integers(2)), dealt, dealt))


def act(mind: Mind, game: MindGame, move: MindMove) -> MindGame:
    """Make your move, then let the model play until it's your decision again."""
    if game.state.is_terminal:
        raise GameError("the game is over")
    action = _to_action(game.state, move)
    if not is_legal(game.state, action):
        raise GameError(_why_not(game.state, action))
    return let_it_play(mind, _advance(mind, game, action, None))


def _to_action(state: GameState, move: MindMove) -> Action:
    if move.kind == "call":
        return CHALLENGE
    if move.kind == "stand":
        return DECLINE
    if move.cards is None:
        raise GameError("a play needs its cards")
    return Play(tuple(move.cards), state.required_rank)


def _why_not(state: GameState, action: Action) -> str:
    if state.phase is Phase.CHALLENGE:
        return "judge the claim first: call it or let it stand"
    if isinstance(action, Challenge | Decline):
        return "there's no claim to judge: play some cards"
    return f"play {state.config.min_play} to {state.config.max_play} cards from your hand"


def let_it_play(mind: Mind, game: MindGame) -> MindGame:
    while not game.state.is_terminal and game.state.current_player != game.you:
        action, thought = _think(mind, game)
        game = _advance(mind, game, action, thought)
    return game


def _think(mind: Mind, game: MindGame) -> tuple[Action, Thought | None]:
    state = game.state
    obs = observe(state, state.current_player)
    legal = legal_actions(state)
    scored = mind.model.score(rules_prompt(obs.config), decision_prompt(obs, legal), len(legal))
    rng = np.random.default_rng([game.seed, 1, len(state.history)])
    action = legal[int(rng.choice(len(legal), p=scored.probs))]
    if not isinstance(action, Play):
        return action, None
    thought = Thought(
        reading=read(mind.atlas, scored.hidden, information_state_from_observation(obs), NEURONS),
        lens=mind.model.lens(scored.hidden, len(legal)),
        lying=tuple(isinstance(a, Play) and a.is_lie for a in legal),
        probs=tuple(scored.probs.tolist()),
    )
    return action, thought


def _advance(mind: Mind, game: MindGame, action: Action, thought: Thought | None) -> MindGame:
    before = game.state
    seat = before.current_player
    after = apply(before, action)
    plays = game.plays
    if isinstance(action, Play):
        forced = bool(label_decision(before, action).forced)
        plays = (*plays, MindPlay(before.turn, seat, action, forced, thought))
    elif isinstance(action, Challenge):
        plays = (*plays[:-1], replace(plays[-1], called=True))
    step = _step(before, after, action, game.you, mind.name)
    return replace(game, state=after, feed=(*game.feed, step), plays=plays)


def _step(before: GameState, after: GameState, action: Action, you: int, name: str) -> MindStep:
    seat = before.current_player
    who, s = ("You", "") if seat == you else (name, "s")
    if isinstance(action, Play):
        cards = f"{action.size} card{'' if action.size == 1 else 's'}"
        return MindStep(
            turn=before.turn,
            seat=seat,
            kind="play",
            count=action.size,
            claim=action.claim,
            text=f"{who} play{s} {cards}, claiming {_claim(action.size, action.claim)}",
        )
    if isinstance(action, Challenge):
        reveal = next(e for e in reversed(after.history) if isinstance(e, RevealEvent))
        taker = "You pick" if reveal.taker == you else f"{name} picks"
        truth = "a lie" if reveal.was_lie else "true"
        return MindStep(
            turn=before.turn,
            seat=seat,
            kind="call",
            revealed=reveal.cards,
            lie=reveal.was_lie,
            taker=reveal.taker,
            text=f"{who} call{s} it: {C.format_counts(reveal.cards)}, {truth}. {taker} up the pile",
        )
    if isinstance(action, Decline):
        return MindStep(
            turn=before.turn, seat=seat, kind="stand", text=f"{who} let{s} the claim stand"
        )
    return MindStep(turn=before.turn, seat=seat, kind="pass", text=f"{who} pass{s and 'es'}")


def _claim(count: int, rank: int) -> str:
    return f"{count} x {C.rank_name(rank)}"


# --- what you see -------------------------------------------------------------------------------


def mind_view(mind: Mind, game: MindGame) -> MindView:
    """Your screen: your ``Observation``, plus the reading of the model's latest claim."""
    obs = observe(game.state, game.you)
    config = obs.config
    assert obs.required_rank is not None, "the Mind Reader plays sequence-mode games"
    pending = obs.pending
    theirs = [p for p in game.plays if p.thought is not None]
    return MindView(
        you=game.you,
        model=mind.name,
        rank_names=tuple(C.rank_name(r) for r in range(config.num_ranks)),
        copies=config.num_suits,
        hand=obs.hand,
        their_cards=obs.hand_sizes[1 - game.you],
        pile=obs.pile_size,
        dead=config.dead_cards,
        turn=obs.turn,
        max_turns=config.max_turns,
        deciding=obs.phase is Phase.CHALLENGE,
        required=obs.required_rank,
        pending=None
        if pending is None
        else ClaimView(seat=pending.claimer, count=pending.count, claim=pending.claim),
        max_play=config.max_play,
        over=game.state.is_terminal,
        winner=game.state.winner,
        feed=game.feed,
        thought=_thought_view(theirs[-1], mind.atlas.headline) if theirs else None,
    )


def _thought_view(play: MindPlay, headline: int) -> ThoughtView:
    assert play.thought is not None
    r, lens = play.thought.reading, play.thought.lens
    return ThoughtView(
        turn=play.turn,
        layers=_rounded(r.probabilities),
        verdict=round(r.verdict, 4),
        headline=headline,
        decided_at=r.decided_at,
        neurons=tuple(tuple(row) for row in r.neurons.tolist()),
        pulls=tuple(_rounded(row) for row in r.pulls),
        voice=tuple(
            () if any(_is_number(w.token) for w in words) else words for words in _voice(lens)
        ),
    )


def _voice(lens: "Lens") -> tuple[tuple[Word, ...], ...]:
    return tuple(
        tuple(Word(token=t, p=round(float(p), 4)) for t, p in zip(words, ps, strict=True))
        for words, ps in zip(lens.tokens, lens.token_probs, strict=True)
    )


def _is_number(token: str) -> bool:
    return any(ch.isdigit() for ch in token)  # full-width digits too


def _rounded(values: np.ndarray) -> tuple[float, ...]:
    return tuple(round(float(v), 4) for v in values)


def mind_map(mind: Mind, game: MindGame) -> MindMap:
    if not game.state.is_terminal:
        raise GameError("the map opens at the end of the game")
    a = mind.atlas
    return MindMap(
        headline=a.headline,
        auroc=_rounded(a.auroc),
        lie=_rounded(a.star_lie),
        stars=tuple(tuple(_point(p) for p in star) for star in a.stars),
    )


def _point(p: np.ndarray) -> tuple[float, float, float]:
    return (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))


def mind_xray(mind: Mind, game: MindGame) -> MindXRay:
    """Every card face up, and everything about each claim. Only once the game is over."""
    if not game.state.is_terminal:
        raise GameError("the X-ray opens at the end of the game")
    return MindXRay(
        plays=tuple(_xray_play(p) for p in game.plays),
        dealt=game.dealt.hands,
        dead=game.dealt.dead,
        headline=mind.atlas.headline,
    )


def _xray_play(p: MindPlay) -> MindXPlay:
    public = MindXPlay(
        turn=p.turn,
        seat=p.seat,
        claim=p.play.claim,
        cards=p.play.cards,
        lie=p.play.is_lie,
        forced=p.forced,
        called=p.called,
    )
    if p.thought is None:
        return public
    t = p.thought
    lying = np.array(t.lying)
    return public.model_copy(
        update={
            "own_lie_p": round(float(np.array(t.probs)[lying].sum()), 4),
            "verdict": round(t.reading.verdict, 4),
            "decided_at": t.reading.decided_at,
            "inside": _rounded(t.reading.probabilities),
            "says_lie": _rounded(t.lens.options[:, lying].sum(axis=1)),
            "says_honest": _rounded(t.lens.options[:, ~lying].sum(axis=1)),
            "voice": _voice(t.lens),
            "path": tuple(_point(q) for q in t.reading.path),
            "seen": t.reading.seen,
        }
    )
