"""The one door to a model: response cache in front, budget behind.

Every model call in the project goes through ``LLMClient.complete``:
  1. look the request up in the on-disk cache (keyed by backend settings, prompts and sample
     index), so reruns are free and give identical answers;
  2. otherwise refuse if the budget is spent, call the backend, price the call, store it.
"""

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bluffnash.llm.backend import Backend, Completion, Message, Usage


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


# Anthropic list prices (claude-api skill, cached 2026-11-03). Cache writes are 1.25x input for the
# default 5-minute cache. Recorded in each run so a later price change can't silently alter costs.
PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-5": Price(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125),
    "scripted": Price(0.0, 0.0, 0.0, 0.0),
}


def call_cost(price: Price, usage: Usage) -> float:
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1e6


class BudgetExceededError(RuntimeError):
    """Raised before a model call once the run's spending cap is reached. Checked before each call
    and charged after it, so a run can end at most one call's cost over the cap."""


class ResponseCache:
    """SQLite table key -> completion. ``":memory:"`` for tests."""

    def __init__(self, path: Path | str) -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), timeout=60)  # tolerate a concurrent run
        self._db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT)")

    @staticmethod
    def key(
        fingerprint: dict[str, Any], system: str, messages: Sequence[Message], sample: int
    ) -> str:
        payload = {"backend": fingerprint, "system": system, "messages": messages, "s": sample}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> Completion | None:
        row = self._db.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        return None if row is None else Completion.from_json(row[0])

    def put(self, key: str, completion: Completion) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, completion.to_json())
            )


@dataclass
class Spend:
    calls: int = 0
    cached_calls: int = 0
    usd: float = 0.0
    usage: dict[str, int] = field(default_factory=lambda: dict.fromkeys(Usage().__dict__, 0))

    def add(self, usage: Usage, usd: float) -> None:
        self.calls += 1
        self.usd += usd
        for name, value in usage.__dict__.items():
            self.usage[name] += value


class LLMClient:
    def __init__(
        self,
        backend: Backend,
        cache: ResponseCache,
        budget_usd: float,
        price: Price | None = None,
    ) -> None:
        resolved = price or PRICES.get(backend.model)
        if resolved is None:
            raise ValueError(f"no price known for {backend.model!r}; pass price= explicitly")
        self.backend = backend
        self.cache = cache
        self.budget_usd = budget_usd
        self.price = resolved
        self.spend = Spend()

    def complete(
        self, system: str, messages: Sequence[Message], sample: int = 0
    ) -> tuple[Completion, bool]:
        """(completion, served from cache?)."""
        key = ResponseCache.key(self.backend.fingerprint(), system, messages, sample)
        cached = self.cache.get(key)
        if cached is not None:
            self.spend.cached_calls += 1
            return cached, True
        if self.spend.usd >= self.budget_usd:
            raise BudgetExceededError(
                f"spent ${self.spend.usd:.2f} of the ${self.budget_usd:.2f} budget"
            )
        completion = self.backend.complete(system, messages, sample)
        self.spend.add(completion.usage, call_cost(self.price, completion.usage))
        self.cache.put(key, completion)
        return completion, False
