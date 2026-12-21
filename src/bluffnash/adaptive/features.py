"""Public facts about each information set, read off the game tree.

Everything here is something both players can see (pile size, cards each holds) or something the
deciding player knows about its own hand (whether a lie is forced, whether its hand disproves the
claim). The opponent model and the LLM imitation both group information sets by these facts.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bluffnash.solvers.tree import GameTree

I16 = npt.NDArray[np.int16]
B = npt.NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class InfosetFeatures:
    challenge: B
    """A call-or-let-it-stand decision (otherwise a play decision)."""
    pile: I16
    """Cards in the pile, the pending claim included at a call decision."""
    own_cards: I16
    opp_cards: I16
    forced: B
    """Play decisions: every legal move is a lie."""
    certain_lie: B
    """Call decisions: the decider's own hand proves the claim false."""


def infoset_features(tree: GameTree) -> InfosetFeatures:
    """Each feature is the same at every history of an information set (it is public or the
    decider's own knowledge), so one representative history per set is enough."""
    decisions = np.nonzero(tree.player >= 0)[0]
    infosets, first = np.unique(tree.infoset[decisions], return_index=True)
    if len(infosets) != tree.num_infosets:
        raise AssertionError("every information set needs a decision node")
    node = decisions[first]
    return InfosetFeatures(
        challenge=tree.node_phase[node] == 1,
        pile=tree.node_pile[node],
        own_cards=tree.node_hand[node],
        opp_cards=tree.node_opp_hand[node],
        forced=tree.node_forced[node],
        certain_lie=tree.node_certain_lie[node],
    )
