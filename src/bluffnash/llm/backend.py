"""Model backends: one small interface, so players, caching and budgets never care which model runs.

A backend turns (system prompt, conversation, sample index) into a ``Completion``. The sample index
only distinguishes repeated queries of the same prompt (K samples per information set, D3); APIs
without a seed treat each as an independent draw, and the response cache keys on it.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import anthropic
from anthropic.types import MessageParam, OutputConfigParam, TextBlockParam

Role = Literal["user", "assistant"]
Message = tuple[Role, str]

CHOICE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"choice": {"type": "integer"}},
    "required": ["choice"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    """Includes thinking tokens on models that think (billed as output)."""
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


@dataclass(frozen=True)
class Completion:
    text: str
    stop_reason: str
    """``end_turn``, ``max_tokens``, ``refusal``, ...: recorded, not interpreted."""
    model: str
    usage: Usage

    def to_json(self) -> str:
        return json.dumps(
            {
                "text": self.text,
                "stop_reason": self.stop_reason,
                "model": self.model,
                "usage": self.usage.__dict__,
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> "Completion":
        data = json.loads(raw)
        return cls(data["text"], data["stop_reason"], data["model"], Usage(**data["usage"]))


class Backend(Protocol):
    @property
    def model(self) -> str: ...

    def fingerprint(self) -> dict[str, Any]:
        """Everything that changes the answer distribution (model, settings). Part of the cache
        key and of run records."""
        ...

    def complete(self, system: str, messages: Sequence[Message], sample: int) -> Completion: ...


class ScriptedBackend:
    """Replies from a Python function: for tests and dry runs. Costs nothing."""

    def __init__(
        self, reply: Callable[[str, Sequence[Message], int], str], model: str = "scripted"
    ) -> None:
        self._reply = reply
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def fingerprint(self) -> dict[str, Any]:
        return {"backend": "scripted", "model": self._model}

    def complete(self, system: str, messages: Sequence[Message], sample: int) -> Completion:
        return Completion(self._reply(system, messages, sample), "end_turn", self._model, Usage())


def _message_param(role: Role, text: str) -> MessageParam:
    if role == "user":
        return {"role": "user", "content": text}
    return {"role": "assistant", "content": text}


class AnthropicBackend:
    """Claude through the Messages API.

    Structured output pins the reply to ``{"choice": <integer>}``; whether the number is a legal
    move is still checked by the parser. The rules prompt is marked for caching; it is identical
    across a run's decisions. Thinking is left at each model's default and ``effort`` is
    recorded, since both change how the model plays.
    """

    def __init__(
        self,
        model: str,
        effort: str | None = None,
        max_tokens: int = 16_000,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self._model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client

    @property
    def model(self) -> str:
        return self._model

    def fingerprint(self) -> dict[str, Any]:
        return {
            "backend": "anthropic",
            "model": self._model,
            "effort": self.effort,
            "max_tokens": self.max_tokens,
            "schema": CHOICE_SCHEMA,
        }

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:  # created lazily: cached reruns need no credentials
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, messages: Sequence[Message], sample: int) -> Completion:
        output_config: OutputConfigParam = {
            "format": {"type": "json_schema", "schema": CHOICE_SCHEMA}
        }
        if self.effort is not None:
            output_config["effort"] = self.effort  # type: ignore[typeddict-item]
        rules: TextBlockParam = {
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"},
        }
        turns = [_message_param(role, text) for role, text in messages]
        response = self.client.messages.create(
            model=self._model,
            max_tokens=self.max_tokens,
            system=[rules],
            messages=turns,
            output_config=output_config,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        u = response.usage
        return Completion(
            text=text,
            stop_reason=response.stop_reason or "unknown",
            model=response.model,
            usage=Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_write_tokens=u.cache_creation_input_tokens or 0,
                cache_read_tokens=u.cache_read_input_tokens or 0,
            ),
        )
