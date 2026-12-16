"""Glass Mind Bluff: you against a table of characters and the Shark AI, with your own AI, the
Oracle, reasoning in plain view from your seat (D33).

- **Characters** play by fixed habits (``ProfileBot``). **Shark** is the recommender at full Shark,
  with its own tracker and card counting from its own seat.
- **The Oracle** is the advisor on your side: card counting from your seat (the heat map), the
  bluff chance of every claim, and advice blended by the Nash-Shark dial.
- **Your screen** (``public_view``) is built only from your seat's tracker and belief, never from
  the real hands. Shark's thoughts would leak its cards (its heat map shows what it holds by
  absence), so they stay hidden until the X-ray at the end.

A session is a frozen value: every move returns a new one. Randomness comes from the seed and the
turn number, so a game replays exactly from its seed and your moves.
"""

from dataclasses import dataclass, replace

import numpy as np

from bluffnash.advisor import tracker as TR
from bluffnash.advisor.belief import (
    Belief,
    PlayModel,
    new_belief,
    p_lie,
    sample_deals,
    unseen_copies,
    update,
)
from bluffnash.advisor.follow import entry_for
from bluffnash.advisor.policies import ProfileBot
from bluffnash.advisor.recommend import Recommendation, recommend
from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Action, Challenge, Pass, Play
from bluffnash.engine.events import RevealEvent, SetAsideEvent
from bluffnash.engine.house import table as T
from bluffnash.engine.house.events import FinishEvent
from bluffnash.engine.house.rules import house_config
from bluffnash.engine.house.state import HouseState, apply, new_random_game
from bluffnash.web.schema import (
    AdviceView,
    LastView,
    Move,
    OptionView,
    SeatView,
    Step,
    View,
    XPlay,
    XRay,
    XSeat,
)

YOU = 0
SHARK = 1
ORACLE_PARTICLES = 600
SHARK_PARTICLES = 400
ORACLE_WORLDS = 32
SHARK_WORLDS = 24
HEAT_SAMPLES = 300


class GameError(ValueError):
    """A move or request the game can't take, with a message for the player."""


@dataclass(frozen=True, slots=True)
class Character:
    name: str
    title: str
    blurb: str
    model: PlayModel | None
    """Their habits; None for Shark, who plays by the recommender."""


ROSTER: tuple[Character, ...] = (
    Character("Shark", "the AI", "Counts every card and plays the odds.", None),
    Character(
        "Maya",
        "the Ghost",
        "Bluffs whenever she thinks she can get away with it.",
        PlayModel(stuck_bluff=0.9, able_bluff=0.35, able_pass=0.05, call_rate=0.15),
    ),
    Character(
        "Ali",
        "the Honest",
        "Plays it straight. Folds rather than lie.",
        PlayModel(stuck_bluff=0.15, able_bluff=0.03, able_pass=0.1, call_rate=0.25),
    ),
    Character(
        "Sam",
        "the Sheriff",
        "Trusts nobody. Calls anything that moves.",
        PlayModel(stuck_bluff=0.5, able_bluff=0.15, able_pass=0.1, call_rate=0.6),
    ),
    Character(
        "Zoe",
        "the Wildcard",
        "Nobody, including Zoe, knows what Zoe will do.",
        PlayModel(stuck_bluff=0.6, able_bluff=0.5, able_pass=0.3, call_rate=0.35),
    ),
)
_YOU = Character("You", "", "", None)


@dataclass(frozen=True, slots=True)
class Observer:
    """One seat's view: its tracker and its card counting."""

    tracker: TR.Tracker
    belief: Belief


@dataclass(frozen=True, slots=True)
class PlayRecord:
    """Private until the X-ray: a play's real cards and what each AI believed about it."""

    turn: int
    seat: int
    cards: C.Counts
    claim: int
    oracle: float | None
    shark: float | None
    caller: int | None = None


@dataclass(frozen=True, slots=True)
class GlassGame:
    seed: int
    dealt: HouseState
    state: HouseState
    seats: tuple[Character, ...]
    you: Observer
    shark: Observer
    dial: float
    advice: Recommendation | None
    feed: tuple[Step, ...]
    plays: tuple[PlayRecord, ...]


# --- starting and playing ----------------------------------------------------------------------


def new_glass_game(players: int, seed: int, dial: float) -> tuple[GlassGame, list[Step]]:
    """Deal a new game and let the table play until it's your turn."""
    if not 3 <= players <= len(ROSTER) + 1:
        raise GameError(f"play with 3 to {len(ROSTER) + 1} players")
    _check_dial(dial)
    config = house_config(players)
    state = new_random_game(config, np.random.default_rng([seed, 0]))
    first = state.current_player

    def observer(seat: int, particles: int) -> Observer:
        tracker = TR.new_tracker(config, seat, first, state.hands[seat])
        rng = np.random.default_rng([seed, 1, seat])
        return Observer(tracker, new_belief(tracker, rng, particles))

    game = GlassGame(
        seed=seed,
        dealt=state,
        state=state,
        seats=(_YOU, *ROSTER[: players - 1]),
        you=observer(YOU, ORACLE_PARTICLES),
        shark=observer(SHARK, SHARK_PARTICLES),
        dial=dial,
        advice=None,
        feed=(),
        plays=(),
    )
    return _run_table(game)


def act(game: GlassGame, action: Action) -> tuple[GlassGame, list[Step]]:
    """Make your move, then let the table play until it's your turn again or the game ends."""
    _check_move(game, action)
    game, step = _advance(game, action)
    game, steps = _run_table(game)
    return game, [step, *steps]


def set_dial(game: GlassGame, dial: float) -> GlassGame:
    _check_dial(dial)
    game = replace(game, dial=dial)
    return replace(game, advice=_advise(game))


def _check_dial(dial: float) -> None:
    if not 0.0 <= dial <= 1.0:
        raise GameError("the dial runs from 0 (Nash) to 1 (Shark)")


def _check_move(game: GlassGame, action: Action) -> None:
    t = game.state.table
    if t.is_terminal:
        raise GameError("the game is over")
    if t.current_player != YOU:
        raise GameError("it isn't your turn")
    if isinstance(action, Challenge) and not T.can_call(t):
        raise GameError("you can't call now: there's no play of someone else's to call")
    if isinstance(action, Pass) and not T.can_pass(t):
        raise GameError("you can't pass now: you're leading, so play some cards")
    if isinstance(action, Play):
        if len(action.cards) != t.config.num_ranks or any(c < 0 for c in action.cards):
            raise GameError("that isn't a set of cards")
        if not C.contains(game.state.hands[YOU], action.cards):
            raise GameError("you don't hold those cards")
        if not T.play_is_legal(t, action.size, action.claim):
            raise GameError(_play_rule(t))


def _play_rule(t: T.Table) -> str:
    sizes = T.play_sizes(t)
    if t.round_rank is not None:
        rank = C.rank_name(t.round_rank)
        return f"add {sizes[0]} to {sizes[-1]} cards, claiming {rank}s"
    return f"lead {sizes[0]} to {sizes[-1]} cards" if len(sizes) else "you can't lead now"


def _run_table(game: GlassGame) -> tuple[GlassGame, list[Step]]:
    steps = []
    while not game.state.is_terminal and game.state.current_player != YOU:
        game, step = _advance(game, _bot_move(game))
        steps.append(step)
    return replace(game, advice=_advise(game)), steps


def _rng(game: GlassGame, salt: int) -> np.random.Generator:
    return np.random.default_rng([game.seed, 2, game.state.turn, salt])


def _bot_move(game: GlassGame) -> Action:
    seat = game.state.current_player
    rng = _rng(game, seat)
    model = game.seats[seat].model
    if model is None:
        rec = recommend(game.shark.tracker, game.shark.belief, rng, dial=1.0, worlds=SHARK_WORLDS)
        return rec.pick
    return ProfileBot(model).decide(game.state.hands[seat], game.state.table, rng)


def _advise(game: GlassGame) -> Recommendation | None:
    if game.state.is_terminal or game.state.current_player != YOU:
        return None
    rng = _rng(game, 99)
    return recommend(game.you.tracker, game.you.belief, rng, dial=game.dial, worlds=ORACLE_WORLDS)


def _follow(
    observer: Observer,
    before: HouseState,
    after: HouseState,
    action: Action,
    rng: np.random.Generator,
) -> Observer:
    entry = entry_for(observer.tracker, before, after, action)
    tracker = TR.apply(observer.tracker, entry)
    return Observer(tracker, update(observer.belief, observer.tracker, entry, tracker, rng))


def _advance(game: GlassGame, action: Action) -> tuple[GlassGame, Step]:
    before = game.state
    seat = before.current_player
    after = apply(before, action)
    you = _follow(game.you, before, after, action, _rng(game, 50))
    shark = _follow(game.shark, before, after, action, _rng(game, 51))
    events = after.table.history[len(before.table.history) :]
    finished = tuple(e.player for e in events if isinstance(e, FinishEvent))
    plays = game.plays
    name = game.seats[seat].name
    if isinstance(action, Play):
        oracle = None if seat == YOU else p_lie(you.belief, you.tracker)
        shark_p = None if seat == SHARK else p_lie(shark.belief, shark.tracker)
        plays = (*plays, PlayRecord(before.turn, seat, action.cards, action.claim, oracle, shark_p))
        step = Step(
            turn=before.turn,
            seat=seat,
            kind="play",
            count=action.size,
            claim=action.claim,
            p_lie=oracle,
            finished=finished,
            text=f"{name} {_verb(seat, 'play')} {_claim_text(action.size, action.claim)}",
        )
    elif isinstance(action, Challenge):
        reveal = next(e for e in events if isinstance(e, RevealEvent))
        plays = (*plays[:-1], replace(plays[-1], caller=seat))
        verdict = "a bluff" if reveal.was_lie else "true"
        taker = game.seats[reveal.taker].name
        step = Step(
            turn=before.turn,
            seat=seat,
            kind="call",
            revealed=reveal.cards,
            lie=reveal.was_lie,
            taker=reveal.taker,
            finished=finished,
            text=f"{name} {_verb(seat, 'call')}: {C.format_counts(reveal.cards)}, {verdict}. "
            f"{taker} {'take' if reveal.taker == YOU else 'takes'} the stack.",
        )
    else:
        aside = any(isinstance(e, SetAsideEvent) for e in events)
        step = Step(
            turn=before.turn,
            seat=seat,
            kind="pass",
            set_aside=aside,
            finished=finished,
            text=f"{name} {_verb(seat, 'pass')}"
            + (". Everyone passed: the stack is set aside." if aside else ""),
        )
    new = replace(game, state=after, you=you, shark=shark, feed=(*game.feed, step), plays=plays)
    return new, step


def _verb(seat: int, verb: str) -> str:
    """The verb for a seat: 'You play', 'Maya plays'."""
    if seat == YOU:
        return verb
    return verb + ("es" if verb.endswith("ss") else "s")


_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")


def _spoken(count: int, claim: int) -> str:
    """A claim as said at the table: “two Js”."""
    noun = C.rank_name(claim) + ("s" if count != 1 else "")
    return f"“{_WORDS[count]} {noun}”"


def _claim_text(count: int, claim: int) -> str:
    return f"{count} card{'s' if count != 1 else ''}: {_spoken(count, claim)}"


# --- what you see ------------------------------------------------------------------------------


def to_action(move: Move) -> Action:
    if move.kind == "call":
        return Challenge()
    if move.kind == "pass":
        return PASS
    if move.cards is None or move.claim is None:
        raise GameError("a play needs its cards and a claim")
    return Play(tuple(move.cards), move.claim)


def to_move(action: Action) -> Move:
    if isinstance(action, Play):
        return Move(kind="play", cards=action.cards, claim=action.claim)
    return Move(kind="call" if isinstance(action, Challenge) else "pass")


def move_label(action: Action) -> str:
    if isinstance(action, Challenge):
        return "Call bluff"
    if not isinstance(action, Play):
        return "Pass"
    return f"{C.format_counts(action.cards)} as {_spoken(action.size, action.claim)}"


def public_view(game: GlassGame) -> View:
    """Your screen. Reads only your tracker and belief (never ``game.state``)."""
    tracker, belief = game.you.tracker, game.you.belief
    t = tracker.table
    places = dict(zip(t.finished, range(1, len(t.finished) + 1), strict=False))
    if t.is_terminal:
        places = {seat: int(place) for seat, place in enumerate(t.places())}
    seats = tuple(
        SeatView(
            seat=s,
            name=c.name,
            title=c.title,
            blurb=c.blurb,
            cards=t.hand_sizes[s],
            place=places.get(s),
        )
        for s, c in enumerate(game.seats)
    )
    chance = p_lie(belief, tracker)
    last = t.last
    certain = (
        last is not None
        and last.player != YOU
        and (last.count > unseen_copies(tracker, last.claim))
    )
    return View(
        players=t.config.num_players,
        you=YOU,
        shark=SHARK,
        seats=seats,
        rank_names=C.RANK_NAMES[: t.config.num_ranks],
        current=t.current_player,
        round_rank=t.round_rank,
        last=None
        if last is None
        else LastView(seat=last.player, count=last.count, claim=last.claim),
        pile=t.pile_size,
        set_aside=t.discard_size,
        turn=t.turn,
        over=t.is_terminal,
        hand=list(tracker.hand),
        heat=_heat(game),
        p_lie=chance,
        certain=certain,
        dial=game.dial,
        advice=_advice_view(game.advice),
        feed=game.feed,
    )


def _heat(game: GlassGame) -> list[list[float]]:
    rng = np.random.default_rng([game.seed, 3, game.you.tracker.table.turn])
    deals = sample_deals(game.you.belief, game.you.tracker, HEAT_SAMPLES, rng)
    mean = deals.hands.mean(axis=0)
    return [[round(float(x), 3) for x in row] for row in mean]


def _advice_view(rec: Recommendation | None) -> AdviceView | None:
    if rec is None:
        return None
    options = sorted(rec.options, key=lambda o: -o.value)
    return AdviceView(
        options=tuple(
            OptionView(
                label=move_label(o.action),
                honest=(o.action.cards[o.action.claim] == o.action.size)
                if isinstance(o.action, Play)
                else None,
                move=to_move(o.action),
                value=round(o.value, 4),
                nash=round(o.nash, 4),
                mix=round(o.mix, 4),
            )
            for o in options
        ),
        best=move_label(rec.best),
        pick=to_move(rec.pick),
        pick_label=move_label(rec.pick),
        weight=rec.weight,
        risk=round(rec.risk, 4),
    )


# --- the X-ray ---------------------------------------------------------------------------------


def xray(game: GlassGame) -> XRay:
    """Every face-down card of the game, once it's over."""
    if not game.state.is_terminal:
        raise GameError("the X-ray opens at the end of the game")
    places = tuple(int(p) for p in game.state.places())
    plays = tuple(
        XPlay(
            turn=p.turn,
            seat=p.seat,
            count=C.total(p.cards),
            claim=p.claim,
            cards=p.cards,
            lie=p.cards[p.claim] != C.total(p.cards),
            oracle=p.oracle,
            shark=p.shark,
            caller=p.caller,
        )
        for p in game.plays
    )
    seats = tuple(
        XSeat(
            seat=s,
            name=c.name,
            plays=sum(p.seat == s for p in plays),
            lies=sum(p.seat == s and p.lie for p in plays),
            lies_caught=sum(p.seat == s and p.lie and p.caller is not None for p in plays),
            calls=sum(p.caller == s for p in plays),
            calls_right=sum(p.caller == s and p.lie for p in plays),
            place=places[s],
        )
        for s, c in enumerate(game.seats)
    )
    return XRay(plays=plays, seats=seats, places=places, dealt=game.dealt.hands)
