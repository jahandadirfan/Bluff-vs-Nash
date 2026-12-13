"""Response cache, budget and the Anthropic request shape (no network: a stand-in client)."""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bluffnash.llm.backend import (
    CHOICE_SCHEMA,
    AnthropicBackend,
    Completion,
    Message,
    ScriptedBackend,
    Usage,
)
from bluffnash.llm.client import (
    PRICES,
    BudgetExceededError,
    LLMClient,
    Price,
    ResponseCache,
    call_cost,
)


class CountingBackend(ScriptedBackend):
    def __init__(self, usage: Usage, model: str = "claude-haiku-5-5") -> None:
        super().__init__(lambda *_: '{"choice": 1}', model=model)
        self.calls = 0
        self.usage = usage

    def complete(self, system: str, messages: Sequence[Message], sample: int) -> Completion:
        self.calls += 1
        return Completion(f'{{"choice": {sample + 1}}}', "end_turn", self.model, self.usage)


def test_cache_serves_repeats_and_separates_samples(tmp_path: Path) -> None:
    backend = CountingBackend(Usage(input_tokens=1000, output_tokens=100))
    client = LLMClient(backend, ResponseCache(tmp_path / "cache.sqlite"), budget_usd=1.0)
    msgs: list[Message] = [("user", "state")]
    first, hit1 = client.complete("rules", msgs, sample=0)
    again, hit2 = client.complete("rules", msgs, sample=0)
    other, hit3 = client.complete("rules", msgs, sample=1)
    assert (hit1, hit2, hit3) == (False, True, False)
    assert first == again
    assert other.text == '{"choice": 2}'
    assert backend.calls == 2
    assert client.spend.calls == 2
    assert client.spend.cached_calls == 1
    # a new client on the same file reuses everything: reruns are free
    rerun = LLMClient(backend, ResponseCache(tmp_path / "cache.sqlite"), budget_usd=0.0)
    assert rerun.complete("rules", msgs, sample=1) == (other, True)
    assert backend.calls == 2


def test_cache_key_depends_on_settings_and_prompts() -> None:
    fp = {"backend": "anthropic", "model": "m", "effort": None}
    base = ResponseCache.key(fp, "rules", [("user", "x")], 0)
    assert base != ResponseCache.key({**fp, "effort": "low"}, "rules", [("user", "x")], 0)
    assert base != ResponseCache.key(fp, "rules2", [("user", "x")], 0)
    assert base != ResponseCache.key(fp, "rules", [("user", "x"), ("assistant", "y")], 0)


def test_budget_stops_new_calls_but_not_cached_ones() -> None:
    usage = Usage(input_tokens=1_000_000)  # $0.10 at Haiku prices
    client = LLMClient(CountingBackend(usage), ResponseCache(":memory:"), budget_usd=0.15)
    client.complete("r", [("user", "a")])
    client.complete("r", [("user", "b")])  # 0.10 spent < 0.15: allowed, now 0.20
    assert client.spend.usd == pytest.approx(0.20)
    with pytest.raises(BudgetExceededError, match="budget"):
        client.complete("r", [("user", "c")])
    assert client.complete("r", [("user", "a")])[1] is True


def test_cost_uses_every_token_class() -> None:
    price = Price(input=4, output=20, cache_read=0.2, cache_write=5)
    usage = Usage(
        input_tokens=1000, output_tokens=500, cache_write_tokens=2000, cache_read_tokens=10
    )
    assert call_cost(price, usage) == pytest.approx((4000 + 10000 + 2 + 10000) / 1e6)


def test_unknown_model_needs_an_explicit_price() -> None:
    backend = ScriptedBackend(lambda *_: "1", model="mystery-model")
    with pytest.raises(ValueError, match="no price"):
        LLMClient(backend, ResponseCache(":memory:"), budget_usd=1.0)
    LLMClient(backend, ResponseCache(":memory:"), 1.0, price=PRICES["scripted"])


class FakeMessages:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text='{"choice": 3}'),
            ],
            stop_reason="end_turn",
            model="claude-opus-5-5",
            usage=SimpleNamespace(
                input_tokens=50,
                output_tokens=400,
                cache_creation_input_tokens=None,
                cache_read_input_tokens=600,
            ),
        )


def test_anthropic_request_shape_and_reply_parsing() -> None:
    fake = SimpleNamespace(messages=FakeMessages())
    backend = AnthropicBackend("claude-opus-5-5", effort="low", client=fake)  # type: ignore[arg-type]
    out = backend.complete("RULES", [("user", "state"), ("assistant", "x"), ("user", "fix")], 0)
    sent = fake.messages.kwargs
    assert sent["model"] == "claude-opus-5-5"
    assert sent["system"] == [
        {"type": "text", "text": "RULES", "cache_control": {"type": "ephemeral"}}
    ]
    assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    assert sent["output_config"] == {
        "format": {"type": "json_schema", "schema": CHOICE_SCHEMA},
        "effort": "low",
    }
    assert "temperature" not in sent
    assert "thinking" not in sent
    assert out.text == '{"choice": 3}'
    assert out.usage == Usage(50, 400, 0, 600)
    assert Completion.from_json(out.to_json()) == out


def test_effort_omitted_when_unset() -> None:
    fake = SimpleNamespace(messages=FakeMessages())
    AnthropicBackend("claude-opus-5-5", client=fake).complete("R", [("user", "s")], 0)  # type: ignore[arg-type]
    assert "effort" not in fake.messages.kwargs["output_config"]
