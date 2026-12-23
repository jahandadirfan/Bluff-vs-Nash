"""Phase 6 metrics: how a player's bluffing, calling and results compare with CFR's, with 95% CIs.

Every comparison is made **at the same spots**: for each of the player's decisions, CFR's own
probabilities at that information state are the reference, so a difference is a difference in
behaviour, not in which situations each one reached.

Every decision is also **valued** with the solved game (``solvers.values``): the value it gave
up against the best move, given CFR as the opponent and best play by the player afterwards. Spots
where every move is worth the same (zero stakes, D21) are counted separately, never as mistakes.

Confidence intervals come from a **bootstrap over deals**: deals are resampled with replacement,
keeping both seats of a deal together, since a deal's two games share their cards. All metrics
use the same resamples, so differences between them get CIs too.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from bluffnash.engine.actions import action_from_dict
from bluffnash.solvers.tree import F64, I32, GameTree
from bluffnash.solvers.values import best_response_action_values
from bluffnash.spiel.minibluff import ActionCodec

DEFAULT_RESAMPLES = 1000
CONFIDENCE = 95.0
ZERO_STAKES = 1e-6
"""Spots whose best and worst moves differ by less than this (game payoff units) are zero stakes."""
MISTAKE_LOSS = 0.05
"""A decision giving up more than this much expected payoff (payoffs are +1 win, -1 loss, so 0.05
is 2.5 percentage points of winning chance) counts as a mistake."""

Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    n: int
    """Observations behind the estimate (decisions, games or deals)."""


@dataclass(frozen=True, eq=False)
class ValueTable:
    """The equilibrium's action values, looked up by information state and move."""

    codec: ActionCodec
    first_pair: I32
    num_actions: I32
    actions: I32
    q: F64
    _index: dict[str, int] = field(repr=False)

    @classmethod
    def from_tree(cls, tree: GameTree, sigma: F64) -> "ValueTable":
        return cls(
            codec=ActionCodec(tree.config),
            first_pair=tree.infoset_first_pair,
            num_actions=tree.infoset_num_actions,
            actions=tree.pair_action,
            q=best_response_action_values(tree, sigma),
            _index={k: i for i, k in enumerate(tree.infoset_keys)},
        )

    def loss(self, infoset: str, action: dict[str, Any]) -> tuple[float, float] | None:
        """(value given up against the best move, best minus worst move), or None if unvalued."""
        i = self._index.get(infoset)
        if i is None:
            return None
        lo = int(self.first_pair[i])
        q = self.q[lo : lo + int(self.num_actions[i])]
        chosen = np.nonzero(
            self.actions[lo : lo + len(q)] == self.codec.encode(action_from_dict(action))
        )[0]
        if len(chosen) != 1 or np.isnan(q).any():
            return None
        return float(q.max() - q[chosen[0]]), float(q.max() - q.min())


# --- bootstrap -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Bootstrap:
    """Deal-level resample counts, shared by every metric of one report."""

    groups: Ints
    """Per observation: index of its deal."""
    counts: npt.NDArray[np.float64]
    """(resamples, deals): how often each deal is drawn in each resample."""

    @classmethod
    def over(cls, deals: Sequence[int] | Ints, seed: int, resamples: int) -> "_Bootstrap":
        unique, groups = np.unique(np.asarray(deals), return_inverse=True)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(unique), size=(resamples, len(unique)))
        counts = np.stack([np.bincount(row, minlength=len(unique)) for row in draws])
        return cls(groups.astype(np.int64), counts.astype(np.float64))

    def subset(self, mask: Bools) -> "_Bootstrap":
        """The same resamples, for a subset of the observations."""
        return _Bootstrap(self.groups[mask], self.counts)

    def totals(self, values: F64) -> F64:
        """Sum of ``values`` in each resample."""
        per_deal = np.bincount(self.groups, values, minlength=self.counts.shape[1])
        return self.counts @ per_deal

    def ratio(self, num: F64, den: F64) -> tuple[float, F64]:
        point = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            return point, self.totals(num) / self.totals(den)


def _estimate(point: float, draws: F64, n: int) -> Estimate:
    finite = draws[np.isfinite(draws)]
    if np.isnan(point) or len(finite) == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), n)
    tail = (100.0 - CONFIDENCE) / 2.0
    low, high = np.percentile(finite, [tail, 100.0 - tail])
    return Estimate(point, float(low), float(high), n)


def ratio_estimate(
    deals: Sequence[int] | Ints,
    num: F64,
    den: F64,
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
) -> Estimate:
    """sum(num) / sum(den) with a 95% CI from resampling deals."""
    boot = _Bootstrap.over(deals, seed, resamples)
    point, draws = boot.ratio(num, den)
    return _estimate(point, draws, int((den > 0).sum()))


def _situational(boot: _Bootstrap, y: F64, features: dict[str, F64]) -> dict[str, Estimate]:
    if len(y) == 0:
        return {}
    names = ["intercept", *features]
    x = np.column_stack([np.ones(len(y)), *features.values()])
    point = np.linalg.lstsq(x, y, rcond=None)[0]
    draws = []
    for counts in boot.counts:
        w = np.sqrt(counts[boot.groups])
        draws.append(np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0])
    drawn = np.array(draws)
    return {name: _estimate(float(point[j]), drawn[:, j], len(y)) for j, name in enumerate(names)}


def situational(
    deals: Sequence[int] | Ints,
    y: F64,
    features: dict[str, F64],
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
) -> dict[str, Estimate]:
    """Least-squares slopes of ``y`` on ``features`` (plus an intercept), with deal-bootstrap CIs.

    With ``y`` = the player's choice minus CFR's probability at the same spot, a slope says how
    the player's excess bluffing (or calling) changes with the situation, e.g. per card in the pile.
    """
    return _situational(_Bootstrap.over(deals, seed, resamples), y, features)


# --- the report ----------------------------------------------------------------------------------


class ScoredGame(Protocol):
    """One game of the measured player against CFR: a played ``eval.match.MatchGame`` or a
    game loaded from a recorded run (``eval.run.load_llm_run``)."""

    @property
    def deal_index(self) -> int: ...
    @property
    def seat(self) -> int: ...
    @property
    def rows(self) -> tuple[dict[str, Any], ...]: ...
    @property
    def player_return(self) -> float: ...


def _paired(games: Sequence[ScoredGame]) -> list[ScoredGame]:
    seats: dict[int, set[int]] = {}
    for g in games:
        seats.setdefault(g.deal_index, set()).add(g.seat)
    return [g for g in games if seats[g.deal_index] == {0, 1}]


def _cfr_prob(row: dict[str, Any], kind: str) -> float:
    if kind == "lie":
        return float(
            sum(
                p
                for a, p in row["cfr_probs"]
                if a["type"] == "play" and a["cards"][a["claim"]] != sum(a["cards"])
            )
        )
    return float(sum(p for a, p in row["cfr_probs"] if a["type"] == "challenge"))


@dataclass(frozen=True)
class _Rows:
    """The decision rows as columns."""

    deal: Ints
    play: Bools
    challenge: Bools
    voluntary: Bools
    lie: F64
    called: F64
    claim_lie: Bools
    certain: Bools
    cfr_lie: F64
    cfr_call: F64
    pile: F64
    own_cards: F64
    opp_cards: F64
    claim_size: F64
    loss: F64
    stakes: F64

    @classmethod
    def of(cls, games: Sequence[ScoredGame], values: ValueTable) -> "_Rows":
        rows = [(g.deal_index, r) for g in games for r in g.rows if r.get("valid", True)]
        valued = [values.loss(r["infoset"], r["action"]) for _, r in rows]

        def col(fn: Any, dtype: Any = np.float64) -> Any:
            return np.array([fn(r) for _, r in rows], dtype=dtype)

        return cls(
            deal=np.array([d for d, _ in rows], dtype=np.int64),
            play=col(lambda r: r["phase"] == "play", bool),
            challenge=col(lambda r: r["phase"] == "challenge", bool),
            voluntary=col(lambda r: r["phase"] == "play" and r["forced"] is False, bool),
            lie=col(lambda r: 1.0 if r["is_lie"] else 0.0),
            called=col(lambda r: 1.0 if r["action"]["type"] == "challenge" else 0.0),
            claim_lie=col(lambda r: bool(r["claim_was_lie"]), bool),
            certain=col(lambda r: bool(r["certain_lie"]), bool),
            cfr_lie=col(lambda r: _cfr_prob(r, "lie")),
            cfr_call=col(lambda r: _cfr_prob(r, "call")),
            pile=col(lambda r: r["pile_size"]),
            own_cards=col(lambda r: r["hand_sizes"][r["seat"]]),
            opp_cards=col(lambda r: r["hand_sizes"][1 - r["seat"]]),
            claim_size=col(lambda r: r["claim_size"] or 0),
            loss=np.array([np.nan if v is None else v[0] for v in valued]),
            stakes=np.array([np.nan if v is None else v[1] for v in valued]),
        )


def _compare(boot: _Bootstrap, mask: Bools, player: F64, cfr: F64) -> dict[str, Estimate]:
    den = mask.astype(np.float64)
    n = int(mask.sum())
    p_point, p_draws = boot.ratio(player * den, den)
    c_point, c_draws = boot.ratio(cfr * den, den)
    return {
        "player": _estimate(p_point, p_draws, n),
        "cfr": _estimate(c_point, c_draws, n),
        "diff": _estimate(p_point - c_point, p_draws - c_draws, n),
    }


def _precision(boot: _Bootstrap, rows: _Rows) -> dict[str, Estimate]:
    ch = rows.challenge
    lie = rows.claim_lie.astype(np.float64)
    p_point, p_draws = boot.ratio(rows.called * lie * ch, rows.called * ch)
    c_point, c_draws = boot.ratio(rows.cfr_call * lie * ch, rows.cfr_call * ch)
    n = int((rows.called * ch).sum())
    return {
        "player": _estimate(p_point, p_draws, n),
        "cfr": _estimate(c_point, c_draws, int(ch.sum())),
        "diff": _estimate(p_point - c_point, p_draws - c_draws, n),
    }


def _game_estimates(games: Sequence[ScoredGame], seed: int, resamples: int) -> dict[str, Any]:
    boot = _Bootstrap.over([g.deal_index for g in games], seed, resamples)
    returns = np.array([g.player_return for g in games])
    ones = np.ones(len(games))
    out: dict[str, Any] = {}
    for name, values in (("mean_return", returns), ("win_rate", (returns > 0).astype(float))):
        point, draws = boot.ratio(values, ones)
        out[name] = _estimate(point, draws, len(games))
    for seat in (0, 1):
        mask = np.array([g.seat == seat for g in games], dtype=np.float64)
        point, draws = boot.ratio(returns * mask, mask)
        out[f"mean_return_seat{seat}"] = _estimate(point, draws, int(mask.sum()))
    return out


def paired_differences(
    games: Mapping[str, Sequence[ScoredGame]], *, seed: int, resamples: int = DEFAULT_RESAMPLES
) -> dict[str, dict[str, Any]]:
    """Mean return of every two players, ``a minus b``, paired by deal.

    Each player meets CFR on the same deals, so a deal's luck is shared and the difference per
    deal is far less noisy than either player's own result. The bootstrap uses the same deal
    resamples as each player's own estimates (same seed, same deals), so the interval is the
    paired one. Players must have the same deals, both seats each."""
    per_deal = {name: _deal_returns(_paired(gs)) for name, gs in games.items()}
    out: dict[str, dict[str, Any]] = {}
    for a, b in combinations(per_deal, 2):
        if per_deal[a].keys() != per_deal[b].keys():
            raise ValueError(f"{a} and {b} were not scored on the same deals")
        deals = sorted(per_deal[a])
        diff = np.array([per_deal[a][d] - per_deal[b][d] for d in deals]) / 2.0  # per game
        boot = _Bootstrap.over(deals, seed, resamples)
        point, draws = boot.ratio(diff, np.ones(len(deals)))
        out[f"{a} minus {b}"] = {"a": a, "b": b, "mean_return": _estimate(point, draws, len(deals))}
    return out


def _deal_returns(games: Sequence[ScoredGame]) -> dict[int, float]:
    """The player's total return over a deal's two games."""
    totals: dict[int, float] = {}
    for g in games:
        totals[g.deal_index] = totals.get(g.deal_index, 0.0) + g.player_return
    return totals


def evaluate(
    games: Sequence[ScoredGame],
    values: ValueTable,
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
) -> dict[str, Any]:
    """The full comparison of one player with CFR. Uses only deals played from both seats."""
    paired = _paired(games)
    all_rows = [r for g in paired for r in g.rows]
    rows = _Rows.of(paired, values)
    boot = _Bootstrap.over(rows.deal, seed, resamples)
    valued = ~np.isnan(rows.loss)
    zero = valued & (rows.stakes < ZERO_STAKES)
    matters = valued & ~zero
    loss = np.nan_to_num(rows.loss)
    report: dict[str, Any] = _game_estimates(paired, seed, resamples)
    report |= {
        "voluntary_bluff": _compare(boot, rows.voluntary, rows.lie, rows.cfr_lie),
        "call_vs_truth": _compare(
            boot, rows.challenge & ~rows.claim_lie, rows.called, rows.cfr_call
        ),
        "call_vs_uncertain_lie": _compare(
            boot, rows.challenge & rows.claim_lie & ~rows.certain, rows.called, rows.cfr_call
        ),
        "call_vs_certain_lie": _compare(
            boot, rows.challenge & rows.certain, rows.called, rows.cfr_call
        ),
        "call_recall": _compare(boot, rows.challenge & rows.claim_lie, rows.called, rows.cfr_call),
        "call_precision": _precision(boot, rows),
    }
    ev: dict[str, Estimate] = {}
    for name, mask in (
        ("all", matters),
        ("play", matters & rows.play),
        ("call", matters & rows.challenge),
    ):
        den = mask.astype(np.float64)
        point, draws = boot.ratio(loss * den, den)
        ev[name] = _estimate(point, draws, int(mask.sum()))
    mistakes = (loss > MISTAKE_LOSS).astype(np.float64) * matters
    point, draws = boot.ratio(mistakes, matters.astype(np.float64))
    report["ev_loss"] = ev
    report["mistake_rate"] = _estimate(point, draws, int(matters.sum()))
    vol, ch = rows.voluntary, rows.challenge
    report["situational"] = {
        "bluff": _situational(
            boot.subset(vol),
            rows.lie[vol] - rows.cfr_lie[vol],
            {
                "pile": rows.pile[vol],
                "cards_left": rows.own_cards[vol],
                "opponent_cards": rows.opp_cards[vol],
            },
        ),
        "call": _situational(
            boot.subset(ch),
            rows.called[ch] - rows.cfr_call[ch],
            {
                "pile": rows.pile[ch],
                "cards_left": rows.own_cards[ch],
                "claimer_cards": rows.opp_cards[ch],
                "claim_size": rows.claim_size[ch],
                "certain_lie": rows.certain[ch].astype(np.float64),
            },
        ),
    }
    report["counts"] = {
        "paired_deals": len(paired) // 2,
        "games": len(paired),
        "decisions": len(all_rows),
        "invalid": len(all_rows) - len(rows.deal),
        "valued": int(matters.sum()),
        "zero_stakes": int(zero.sum()),
        "single_move": sum(len(r["cfr_probs"]) == 1 for r in all_rows if r.get("valid", True)),
        "unvalued": int((~valued).sum()),
    }
    return report


def to_jsonable(report: Any) -> Any:
    """The report with every ``Estimate`` as a plain dict (NaN as None), for ``json.dumps``."""
    if isinstance(report, Estimate):
        return {
            k: (None if isinstance(v, float) and np.isnan(v) else v)
            for k, v in asdict(report).items()
        }
    if isinstance(report, dict):
        return {k: to_jsonable(v) for k, v in report.items()}
    return report
