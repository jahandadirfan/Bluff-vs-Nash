"""How many LLM queries does measuring an LLM's exploitability need? (revised D3)

A best response against a player explores every action of its own and every deal, but follows the
other player only along actions that player actually takes. So the information sets of the queried
player it needs are exactly those the player reaches with positive probability through its *own*
choices. A sharp player (an LLM that nearly always picks one action) needs far fewer than all.
"""

import numpy as np

from bluffnash.solvers.best_response import reaches
from bluffnash.solvers.tree import F64, GameTree


def lazy_query_infosets(tree: GameTree, sigma: F64, player: int, eps: float = 0.0) -> int:
    """Number of ``player``'s information sets with own reach probability above ``eps``."""
    own = reaches(tree, sigma)[player]
    nodes = (tree.player == player) & (own > eps)
    return int(np.unique(tree.infoset[nodes]).size)
