"""Perfect-recall information states.

An information state is everything one player knows at a decision point: their dealt hand, every
public event, and every private thing they did or saw (the exact cards they played face down, and
the cards they picked up from the pile). Recording the player's own hand after each step captures
the private part: hand differences reveal their exact plays and pickups.

The Markov ``Observation`` (current hand + public history) is not enough. Holding {A, A} and playing
an A truthfully leaves the same hand and public history as holding {A, 2} and playing the 2 as an A,
but the player remembers telling the truth in one case and lying in the other. CFR's convergence
guarantee assumes perfect recall, so the solver, best response and LLM policy tables (D3) all key on
this string.

Format (space-separated tokens), e.g. ``p0:AA2 0P1A [A2] 1D``:
  ``pN:<hand>``       viewer and dealt hand
  ``<p>P<n><rank>``   player p played n cards claiming rank
  ``<p>C`` / ``<p>D`` challenge / decline
  ``<p>X``            pass
  ``R<cards><L|T>><taker>``  challenged cards revealed (Lie or Truth), taker picks up the pile
  ``S><leader>``      same_rank pile set aside, leader starts the next round
  ``[<hand>]``        viewer's hand after the step, whenever it changed
"""

from collections.abc import Sequence
from itertools import pairwise

from bluffnash.engine.cards import Counts, rank_name, to_ranks
from bluffnash.engine.events import (
    ChallengeEvent,
    DeclineEvent,
    PassEvent,
    PlayEvent,
    PublicEvent,
    RevealEvent,
    SetAsideEvent,
)
from bluffnash.engine.observation import Observation
from bluffnash.engine.state import GameState


def compact(counts: Counts) -> str:
    return "".join(rank_name(r) for r in to_ranks(counts)) or "-"


def event_token(event: PublicEvent) -> str:
    match event:
        case PlayEvent(player, count, claim):
            return f"{player}P{count}{rank_name(claim)}"
        case ChallengeEvent(player):
            return f"{player}C"
        case DeclineEvent(player):
            return f"{player}D"
        case PassEvent(player):
            return f"{player}X"
        case RevealEvent(_, _, cards, was_lie, taker):
            return f"R{compact(cards)}{'L' if was_lie else 'T'}>{taker}"
        case SetAsideEvent(_, leader):
            return f"S>{leader}"


def initial_tokens(state: GameState, player: int) -> str:
    return f"p{player}:{compact(state.hands[player])}"


def step_tokens(before: GameState, after: GameState, player: int) -> str:
    """Tokens one step adds to ``player``'s information state."""
    tokens = [event_token(e) for e in after.history[len(before.history) :]]
    if after.hands[player] != before.hands[player]:
        tokens.append(f"[{compact(after.hands[player])}]")
    return " ".join(tokens)


def extend_info(info: str, before: GameState, after: GameState, player: int) -> str:
    """``player``'s information state after one more step. The single way strings are extended."""
    tokens = step_tokens(before, after, player)
    return f"{info} {tokens}" if tokens else info


def information_state_from_observation(obs: Observation) -> str:
    """The same string as ``information_state``, rebuilt from one observation: public events
    interleaved with the player's own hand after each change. Lets a player that only sees
    observations (an LLM, a human, the MCP server) look up CFR's strategy."""
    changes = dict(obs.hand_log[1:])
    tokens = [f"p{obs.player}:{compact(obs.hand_log[0][1])}"]
    for seen, event in enumerate(obs.history, start=1):
        tokens.append(event_token(event))
        if seen in changes:
            tokens.append(f"[{compact(changes[seen])}]")
    return " ".join(tokens)


def information_state(states: Sequence[GameState], player: int) -> str:
    """The information state of ``player`` after the sequence of states ``states[0] .. states[-1]``
    (``states[0]`` is the freshly dealt game)."""
    info = initial_tokens(states[0], player)
    for before, after in pairwise(states):
        info = extend_info(info, before, after, player)
    return info
