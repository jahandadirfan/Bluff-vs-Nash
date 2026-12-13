"""Strategy tables: information-state string -> action probabilities. The format every later phase
reads (players, LLM comparisons, the adaptive exploiter) and the way solved strategies are saved.

Saved as one compressed ``.npz``: the info-state keys, each infoset's action ids and probabilities,
the rules config, and free-form metadata (iterations, exploitability, git commit, ...).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy

from bluffnash.engine.config import RulesConfig
from bluffnash.solvers.tree import F64, I32, GameTree


@dataclass(frozen=True, eq=False)
class PolicyTable:
    config: RulesConfig
    keys: tuple[str, ...]
    first_pair: I32
    num_actions: I32
    actions: I32
    """OpenSpiel action id per pair."""
    probs: F64
    meta: dict[str, Any] = field(default_factory=dict)
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {k: i for i, k in enumerate(self.keys)})

    @classmethod
    def from_tree(
        cls, tree: GameTree, sigma: F64, meta: dict[str, Any] | None = None
    ) -> "PolicyTable":
        return cls(
            config=tree.config,
            keys=tree.infoset_keys,
            first_pair=tree.infoset_first_pair,
            num_actions=tree.infoset_num_actions,
            actions=tree.pair_action,
            probs=np.asarray(sigma, dtype=np.float64),
            meta=dict(meta or {}),
        )

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def action_probs(self, key: str) -> dict[int, float]:
        """Action id -> probability at the information state ``key``."""
        i = self._index[key]
        lo = int(self.first_pair[i])
        hi = lo + int(self.num_actions[i])
        return {
            int(a): float(p) for a, p in zip(self.actions[lo:hi], self.probs[lo:hi], strict=True)
        }

    def sigma_for(self, tree: GameTree) -> F64:
        """This table as a strategy array over ``tree``'s pairs (matched by info-state key)."""
        if tree.infoset_keys == self.keys and np.array_equal(tree.pair_action, self.actions):
            return self.probs.copy()
        sigma = np.empty(tree.num_pairs)
        for i, key in enumerate(tree.infoset_keys):
            probs = self.action_probs(key)
            lo = int(tree.infoset_first_pair[i])
            hi = lo + int(tree.infoset_num_actions[i])
            sigma[lo:hi] = [probs[int(a)] for a in tree.pair_action[lo:hi]]
        return sigma

    def to_openspiel(self, game: pyspiel.Game) -> os_policy.TabularPolicy:
        """As an OpenSpiel ``TabularPolicy``, for OpenSpiel's evaluators (small games only)."""
        tab = os_policy.TabularPolicy(game)
        for key, row in tab.state_lookup.items():
            if key in self._index:
                tab.action_probability_array[row, :] = 0.0
                for action, p in self.action_probs(key).items():
                    tab.action_probability_array[row, action] = p
        return tab

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = {
            "keys": "\n".join(self.keys),
            "config": self.config.model_dump_json(),
            "meta": json.dumps(self.meta),
        }
        arrays: dict[str, Any] = {  # Any: numpy stubs type **kwargs against allow_pickle
            "first_pair": self.first_pair,
            "num_actions": self.num_actions,
            "actions": self.actions,
            "probs": self.probs,
        }
        arrays.update({k: np.frombuffer(v.encode(), dtype=np.uint8) for k, v in text.items()})
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "PolicyTable":
        with np.load(path) as data:

            def text(name: str) -> str:
                return bytes(data[name].tobytes()).decode()

            return cls(
                config=RulesConfig.model_validate_json(text("config")),
                keys=tuple(text("keys").split("\n")),
                first_pair=data["first_pair"],
                num_actions=data["num_actions"],
                actions=data["actions"],
                probs=data["probs"],
                meta=json.loads(text("meta")),
            )
