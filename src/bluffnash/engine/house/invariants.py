"""Structural invariants of a house-rules state, checked by the property tests."""

from bluffnash.engine import cards as C
from bluffnash.engine.house.state import HouseState
from bluffnash.engine.invariants import InvariantError


def check_invariants(state: HouseState) -> None:
    cfg = state.config
    piles = (*state.hands, state.pile, state.discard)
    if any(v < 0 for counts in piles for v in counts):
        raise InvariantError("negative card count")
    if tuple(sum(col) for col in zip(*piles, strict=True)) != (cfg.num_suits,) * cfg.num_ranks:
        raise InvariantError("cards created or destroyed")
    if len(set(state.finished)) != len(state.finished):
        raise InvariantError("a player finished twice")
    if any(C.total(state.hands[p]) for p in state.finished):
        raise InvariantError("a finished player holds cards")
    last = state.last.player if state.last is not None else None
    empty = [p for p in state.in_play if C.total(state.hands[p]) == 0]
    if any(p != last for p in empty):
        raise InvariantError("only the player of the callable play may be out of cards")
    if (state.round_rank is None) != (state.last is None):
        raise InvariantError("a round rank exists exactly when there is a callable play")
    if state.last is None and C.total(state.pile) != 0:
        raise InvariantError("cards on the stack with no callable play")
    if state.last is not None and state.last.play.claim != state.round_rank:
        raise InvariantError("the callable play claims a different rank than the round")
    t = state.table
    if t.hand_sizes != state.hand_sizes:
        raise InvariantError("table hand sizes differ from the cards held")
    if t.pile_size != C.total(state.pile) or t.discard_size != C.total(state.discard):
        raise InvariantError("table stack or set-aside size differs from the cards")
    if (t.last is None) != (state.last_cards is None):
        raise InvariantError("the callable play's cards exist exactly when the table has one")
    if t.last is not None and state.last_cards is not None:
        if C.total(state.last_cards) != t.last.count:
            raise InvariantError("the callable play's cards differ from its public size")
        if not C.contains(state.pile, state.last_cards):
            raise InvariantError("the callable play's cards are not in the stack")
    if any(log[-1][1] != hand for log, hand in zip(state.hand_log, state.hands, strict=True)):
        raise InvariantError("hand log out of step with the hands")
    if not state.is_terminal:
        p = state.current_player
        if p in state.finished or C.total(state.hands[p]) == 0:
            raise InvariantError("the player to act is out")
    if state.is_terminal and abs(sum(state.returns())) > 1e-9:
        raise InvariantError("returns are not zero-sum")
