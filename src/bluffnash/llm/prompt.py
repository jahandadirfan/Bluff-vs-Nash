"""Turn an ``Observation`` into the text an LLM sees, and number the legal moves it picks from.

Two parts, split for prompt caching and for clean comparisons across models:
  - ``rules_prompt(config)``: the game rules and answer format. Depends only on the rules, so it
    is byte-identical for every decision of a run and can be cached.
  - ``decision_prompt(obs, legal)``: this decision's state, full history and numbered options.

Built only from the observation (own hand, own hand history, public events), so a prompt cannot
contain hidden cards. The history includes the player's own face-down plays, which the
observation's hand log makes exact: the prompt carries the same information as CFR's
information state (D17), so LLM and CFR answer the same question.
"""

from collections.abc import Sequence

from bluffnash.engine.actions import Action, Challenge, Decline, Pass, Play
from bluffnash.engine.cards import Counts, rank_name, sub, to_ranks, total
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.events import (
    ChallengeEvent,
    DeclineEvent,
    PassEvent,
    PlayEvent,
    RevealEvent,
    SetAsideEvent,
)
from bluffnash.engine.observation import Observation
from bluffnash.engine.state import Phase

PROMPT_VERSION = "v1"
"""Bump whenever the wording changes: it is part of the response-cache key and of run records."""


def cards_text(counts: Counts) -> str:
    ranks = to_ranks(counts)
    return ", ".join(rank_name(r) for r in ranks) if ranks else "no cards"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def claim_text(count: int, rank: int) -> str:
    return f"{count} x {rank_name(rank)}"


def rules_prompt(config: RulesConfig) -> str:
    ranks = ", ".join(rank_name(r) for r in range(config.num_ranks))
    n = config.num_players
    others = "the other player" if n == 2 else "the other players"
    lines = [
        f"You are playing Bluff, a card game of hidden information, against {others}.",
        "",
        "RULES",
        f"- Deck: ranks {ranks}, {config.num_suits} copies of each ({config.deck_size} cards). "
        f"Each of the {n} players is dealt {config.hand_size} cards. "
        f"{_plural(config.dead_cards, 'card')} are dealt to nobody and stay hidden all game, "
        "so nobody can be sure where every card is.",
        "- Players take turns. On your turn you place "
        + (
            f"{config.min_play} card(s) face down"
            if config.min_play == config.max_play
            else f"{config.min_play} to {config.max_play} cards face down"
        )
        + " on a shared pile and claim they are all of one rank.",
    ]
    if config.claim_mode == "sequence":
        lines.append(
            f"- Claims follow a fixed sequence: the first play must claim {rank_name(0)}, "
            f"the next the following rank, and so on, wrapping from "
            f"{rank_name(config.num_ranks - 1)} back to {rank_name(0)}. Your cards do not "
            "have to match the claim: playing other cards is a lie (a bluff)."
        )
    else:
        lines.append(
            "- The player starting a round claims any rank; everyone else in the round must "
            "claim the same rank or pass. Your cards do not have to match the claim: playing "
            "other cards is a lie (a bluff). When everyone else passes in a row, the pile is set "
            "aside face down for good and the last player who played starts a new round."
        )
    if config.min_play > 1:
        lines.append(
            f"- With fewer than {config.min_play} cards left you "
            + (
                "must play them all at once."
                if config.allow_single_final
                else "cannot play and must pass."
            )
        )
    if n == 2:
        who = "your opponent may"
    elif config.challenge_rights == "any":
        who = "each other player, in turn order, may"
    else:
        who = "only the next player may"
    lines += [
        f"- After a claim, {who} challenge it ('call bluff') or let it stand. A challenge "
        "turns the claimed cards face up: if the claim was a lie, "
        "the claimer picks up the whole pile; if it was true, the challenger picks it up.",
        "- You win by getting rid of all your cards: your last claim must not be caught as a "
        "lie. If you empty your hand with a lie and it is challenged, you pick up the pile.",
        f"- After {config.max_turns} turns the game ends in a draw.",
        "",
        "Each turn you will see your hand, what has happened so far (including the cards you "
        "yourself played face down), and a numbered list of your legal moves.",
        'Answer with JSON only, in the form {"choice": N}, where N is the number of your move.',
    ]
    return "\n".join(lines)


def _player(p: int, me: int) -> str:
    return "You" if p == me else f"Player {p}"


def history_lines(obs: Observation) -> list[str]:
    """Readable history: public events, with this player's own face-down cards and pickups."""
    me = obs.player
    changes = dict(obs.hand_log[1:])
    hand = obs.hand_log[0][1]
    lines = [f"You were dealt: {cards_text(hand)}."]
    for seen, event in enumerate(obs.history, start=1):
        new_hand = changes.get(seen)
        match event:
            case PlayEvent(p, count, claim):
                who, n_cards = _player(p, me), _plural(count, "card")
                text = f"{who} played {n_cards}, claiming {claim_text(count, claim)}"
                if p == me and new_hand is not None:
                    played = sub(hand, new_hand)
                    truth = "truthful" if played[claim] == count else "a lie"
                    text += f" (you actually played {cards_text(played)}: {truth})"
                lines.append(text + ".")
            case ChallengeEvent(p):
                lines.append(f"{_player(p, me)} challenged.")
            case DeclineEvent(p):
                lines.append(f"{_player(p, me)} let the claim stand.")
            case PassEvent(p):
                lines.append(f"{_player(p, me)} passed.")
            case RevealEvent(_, _, cards, was_lie, taker):
                verdict = "a lie" if was_lie else "true"
                lines.append(
                    f"The cards were {cards_text(cards)}: the claim was {verdict}. "
                    f"{_player(taker, me)} picked up the pile."
                )
            case SetAsideEvent(count, leader):
                lines.append(
                    f"Everyone else passed: {_plural(count, 'card')} set aside. "
                    f"{_player(leader, me)} start{'' if leader == me else 's'} a new round."
                )
        if new_hand is not None:
            hand = new_hand
            if not isinstance(event, PlayEvent) or event.player != me:
                lines.append(f"Your hand is now: {cards_text(hand)}.")
    return lines


def option_text(action: Action) -> str:
    match action:
        case Play(cards, claim):
            n = total(cards)
            return f"Play {cards_text(cards)}, claiming {claim_text(n, claim)}"
        case Challenge():
            return "Challenge the claim (call bluff)"
        case Decline():
            return "Let the claim stand"
        case Pass():
            return "Pass"
    raise TypeError(f"unknown action {action!r}")


def decision_prompt(obs: Observation, legal: Sequence[Action]) -> str:
    me = obs.player
    sizes = ", ".join(
        f"{_player(p, me)}: {_plural(s, 'card')}" for p, s in enumerate(obs.hand_sizes)
    )
    lines = [
        f"You are Player {me}. Turn {obs.turn + 1} of at most {obs.config.max_turns}.",
        f"Your hand: {cards_text(obs.hand)}.",
        f"Cards in hand: {sizes}. Cards in the pile: {obs.pile_size}.",
        "",
        "What has happened so far:",
        *(f"- {line}" for line in history_lines(obs)),
        "",
    ]
    if obs.phase is Phase.CHALLENGE:
        assert obs.pending is not None
        c = obs.pending
        lines.append(
            f"Decision: {_player(c.claimer, me)} just claimed "
            f"{claim_text(c.count, c.claim)}. Do you challenge?"
        )
    else:
        lines.append("Decision: your turn to play.")
    lines.append("Your legal moves:")
    lines += [f"{i}. {option_text(a)}" for i, a in enumerate(legal, start=1)]
    lines.append('Reply with JSON only: {"choice": N}.')
    return "\n".join(lines)
