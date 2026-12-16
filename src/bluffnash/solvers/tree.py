"""The whole game tree as flat numpy arrays: the input to the vectorised CFR and best response.

Every history (one per deal x action sequence) becomes a row. Rows are sorted by depth, so
depth level ``d`` occupies ``level_starts[d]:level_starts[d + 1]`` and every node's parent sits
in the level before it. A CFR iteration is then a few array operations per level instead of a
Python call per node, which is 10-100x faster and runs unchanged on a GPU (swap numpy for torch).

Each information set's actions get consecutive "pair" indices (infoset x action). Strategies,
regrets and average strategies are arrays over pairs.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from bluffnash.engine.actions import Challenge, Play
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.infoset import extend_info, initial_tokens
from bluffnash.engine.labels import situation_labels
from bluffnash.engine.state import Phase, apply, legal_actions, new_game
from bluffnash.provenance import engine_fingerprint
from bluffnash.spiel.minibluff import ActionCodec, enumerate_deals

I32 = npt.NDArray[np.int32]
F64 = npt.NDArray[np.float64]
B = npt.NDArray[np.bool_]

TERMINAL_BLANKS: tuple[tuple[str, object], ...] = (
    ("infoset", -1), ("phase", -1), ("forced", False), ("hand", 0), ("opp_hand", 0),
    ("claim_lie", False), ("certain_lie", False),
)  # fmt: skip


@dataclass(frozen=True, eq=False)
class GameTree:
    config: RulesConfig
    # nodes, sorted by depth
    depth: I32
    level_starts: npt.NDArray[np.int64]
    parent: I32
    """Parent node, -1 for the roots (one root per deal)."""
    pair: I32
    """The (infoset, action) pair played at the parent to reach this node; -1 for roots."""
    player: npt.NDArray[np.int8]
    """Player to move, -1 at terminal nodes."""
    infoset: I32
    """Information set of the player to move, -1 at terminal nodes."""
    utility: F64
    """Player 0's payoff at terminal nodes (0 elsewhere). Player 1 gets the negative."""
    chance: F64
    """Probability of this node's deal."""
    # information sets
    infoset_keys: tuple[str, ...]
    infoset_player: npt.NDArray[np.int8]
    infoset_first_pair: I32
    infoset_num_actions: I32
    # pairs
    pair_infoset: I32
    pair_action: I32
    """OpenSpiel action id (``ActionCodec``) of each pair."""
    # labels for analysis (decision nodes)
    node_phase: npt.NDArray[np.int8] = field(repr=False)
    """0 = play decision, 1 = challenge decision, -1 terminal."""
    node_forced: B = field(repr=False)
    """Play decisions with no honest option."""
    node_pile: npt.NDArray[np.int16] = field(repr=False)
    node_hand: npt.NDArray[np.int16] = field(repr=False)
    node_opp_hand: npt.NDArray[np.int16] = field(repr=False)
    node_turn: npt.NDArray[np.int16] = field(repr=False)
    node_claim_lie: B = field(repr=False)
    """Challenge decisions: the claim being judged is a lie."""
    node_certain_lie: B = field(repr=False)
    """Challenge decisions: the decider's own hand proves the claim false."""
    pair_is_lie: B = field(repr=False)
    pair_is_challenge: B = field(repr=False)
    engine_hash: str = ""
    """``provenance.engine_fingerprint()`` of the code that built the tree."""

    @property
    def num_nodes(self) -> int:
        return len(self.parent)

    @property
    def num_infosets(self) -> int:
        return len(self.infoset_player)

    @property
    def num_pairs(self) -> int:
        return len(self.pair_infoset)

    @property
    def num_levels(self) -> int:
        return len(self.level_starts) - 1

    @property
    def pair_player(self) -> npt.NDArray[np.int8]:
        return self.infoset_player[self.pair_infoset]

    def uniform_policy(self) -> F64:
        return 1.0 / self.infoset_num_actions[self.pair_infoset].astype(np.float64)

    def level(self, d: int) -> slice:
        return slice(int(self.level_starts[d]), int(self.level_starts[d + 1]))

    # -- persistence (building a big tree takes minutes; loading takes a second) --

    _ARRAYS: ClassVar[tuple[str, ...]] = (
        "depth", "level_starts", "parent", "pair", "player", "infoset", "utility", "chance",
        "infoset_player", "infoset_first_pair", "infoset_num_actions", "pair_infoset",
        "pair_action", "node_phase", "node_forced", "node_pile", "node_hand", "node_opp_hand",
        "node_turn", "node_claim_lie", "node_certain_lie", "pair_is_lie", "pair_is_challenge",
    )  # fmt: skip

    def save(self, path: Path) -> None:
        arrays = {name: getattr(self, name) for name in self._ARRAYS}
        if any("\n" in k for k in self.infoset_keys):
            raise ValueError("info-state keys must not contain newlines")
        keys = np.frombuffer("\n".join(self.infoset_keys).encode(), dtype=np.uint8)
        config = np.frombuffer(self.config.model_dump_json().encode(), dtype=np.uint8)
        engine = np.frombuffer(self.engine_hash.encode(), dtype=np.uint8)
        np.savez_compressed(path, infoset_keys=keys, config=config, engine_hash=engine, **arrays)

    @classmethod
    def load(cls, path: Path) -> "GameTree":
        with np.load(path) as data:
            arrays = {name: data[name] for name in cls._ARRAYS}
            keys = tuple(data["infoset_keys"].tobytes().decode().split("\n"))
            config = RulesConfig.model_validate_json(data["config"].tobytes().decode())
            engine = data["engine_hash"].tobytes().decode() if "engine_hash" in data.files else ""
        return cls(config=config, infoset_keys=keys, engine_hash=engine, **arrays)


def build_tree(config: RulesConfig) -> GameTree:
    """Enumerate every history of the game (all deals) into a ``GameTree``."""
    if config.num_players != 2:
        raise ValueError("the array solver supports two-player games only")
    codec = ActionCodec(config)
    cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "parent", "pair", "player", "infoset", "utility", "chance", "depth", "phase",
            "forced", "pile", "hand", "opp_hand", "turn", "claim_lie", "certain_lie",
        )
    }  # fmt: skip
    info_index: dict[str, int] = {}
    info_player: list[int] = []
    info_first: list[int] = []
    info_num: list[int] = []
    info_depth: list[int] = []
    info_actions: list[tuple[int, ...]] = []
    pair_infoset: list[int] = []
    pair_action: list[int] = []
    pair_lie: list[bool] = []
    pair_challenge: list[bool] = []

    for deal in enumerate_deals(config):
        root = new_game(config, deal.hands, deal.dead)
        prob = float(deal.probability)
        infos = (initial_tokens(root, 0), initial_tokens(root, 1))
        stack = [(root, infos, -1, -1, 0)]
        while stack:
            s, infos, parent, pair, depth = stack.pop()
            node = len(cols["parent"])
            terminal = s.is_terminal
            p = -1 if terminal else s.current_player
            cols["parent"].append(parent)
            cols["pair"].append(pair)
            cols["player"].append(p)
            cols["chance"].append(prob)
            cols["depth"].append(depth)
            if terminal:
                returns = s.returns()
                if returns[0] != -returns[1]:
                    raise AssertionError("utility stores player 0's payoff; game must be zero-sum")
            cols["utility"].append(returns[0] if terminal else 0.0)
            cols["pile"].append(sum(s.pile))
            cols["turn"].append(s.turn)
            if terminal:
                for name, blank in TERMINAL_BLANKS:
                    cols[name].append(blank)
                continue
            moves = sorted(legal_actions(s), key=codec.encode)
            key = infos[p]
            iid = info_index.get(key)
            if iid is None:
                iid = len(info_player)
                info_index[key] = iid
                info_player.append(p)
                info_first.append(len(pair_infoset))
                info_num.append(len(moves))
                info_depth.append(depth)
                info_actions.append(tuple(map(codec.encode, moves)))
                for a in moves:
                    pair_infoset.append(iid)
                    pair_action.append(codec.encode(a))
                    pair_lie.append(isinstance(a, Play) and a.is_lie)
                    pair_challenge.append(isinstance(a, Challenge))
            elif info_depth[iid] != depth or info_actions[iid] != tuple(map(codec.encode, moves)):
                raise AssertionError(f"inconsistent information set {key!r}")
            labels = situation_labels(s, moves)
            cols["infoset"].append(iid)
            cols["phase"].append(1 if s.phase is Phase.CHALLENGE else 0)
            cols["forced"].append(bool(labels.forced))
            cols["hand"].append(sum(s.hands[p]))
            cols["opp_hand"].append(sum(s.hands[1 - p]))
            cols["claim_lie"].append(bool(labels.claim_was_lie))
            cols["certain_lie"].append(bool(labels.certain_lie))
            first = info_first[iid]
            for offset, a in enumerate(moves):
                child = apply(s, a)
                child_infos = (
                    extend_info(infos[0], s, child, 0),
                    extend_info(infos[1], s, child, 1),
                )
                stack.append((child, child_infos, node, first + offset, depth + 1))

    depth_arr = np.asarray(cols["depth"], dtype=np.int32)
    order = np.argsort(depth_arr, kind="stable")
    new_index = np.empty_like(order)
    new_index[order] = np.arange(len(order))
    parent_old = np.asarray(cols["parent"], dtype=np.int64)[order]
    parent_arr = np.where(parent_old >= 0, new_index[np.maximum(parent_old, 0)], -1)
    depth_sorted = depth_arr[order]
    levels = np.arange(depth_sorted.max() + 2)
    level_starts = np.searchsorted(depth_sorted, levels).astype(np.int64)

    def arr(name: str, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
        column: npt.NDArray[Any] = np.asarray(cols[name], dtype=dtype)[order]
        return column

    keys = [""] * len(info_index)
    for key, iid in info_index.items():
        keys[iid] = key
    return GameTree(
        config=config,
        depth=depth_sorted,
        level_starts=level_starts,
        parent=parent_arr.astype(np.int32),
        pair=arr("pair", np.int32),
        player=arr("player", np.int8),
        infoset=arr("infoset", np.int32),
        utility=arr("utility", np.float64),
        chance=arr("chance", np.float64),
        infoset_keys=tuple(keys),
        infoset_player=np.asarray(info_player, dtype=np.int8),
        infoset_first_pair=np.asarray(info_first, dtype=np.int32),
        infoset_num_actions=np.asarray(info_num, dtype=np.int32),
        pair_infoset=np.asarray(pair_infoset, dtype=np.int32),
        pair_action=np.asarray(pair_action, dtype=np.int32),
        node_phase=arr("phase", np.int8),
        node_forced=arr("forced", np.bool_),
        node_pile=arr("pile", np.int16),
        node_hand=arr("hand", np.int16),
        node_opp_hand=arr("opp_hand", np.int16),
        node_turn=arr("turn", np.int16),
        node_claim_lie=arr("claim_lie", np.bool_),
        node_certain_lie=arr("certain_lie", np.bool_),
        pair_is_lie=np.asarray(pair_lie, dtype=np.bool_),
        pair_is_challenge=np.asarray(pair_challenge, dtype=np.bool_),
        engine_hash=engine_fingerprint(),
    )


def load_or_build_tree(config: RulesConfig, cache: Path) -> GameTree:
    """The tree for ``config`` from ``cache`` if it is there and current, else built and saved."""
    path = cache / f"tree_{config.name}_cap{config.max_turns}.npz"
    if path.exists():
        tree = GameTree.load(path)
        if tree.config == config and tree.engine_hash == engine_fingerprint():
            return tree
        print(f"cached tree {path} is stale (rules or engine changed); rebuilding")
    tree = build_tree(config)
    cache.mkdir(parents=True, exist_ok=True)
    tree.save(path)
    return tree
