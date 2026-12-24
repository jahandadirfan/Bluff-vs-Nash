"""A local model's choice among numbered moves, and its internal state at the moment it chooses.

The prompt is the one the API models get (rules as the system prompt, the decision as the user
turn), put through the model's own chat template with thinking switched off, followed by the start
of the answer, ``{"choice": ``. The next token is then the move's number. One forward pass gives:
- the probability of each legal move: the next-token probabilities of the digits 1..n,
  renormalised over the legal ones (``option_mass`` is how much of the total they held before);
- the residual stream at that last position for every layer (the embeddings, then each block's
  output), which is what the lie probes read. It is taken before any answer token exists, so it
  can only reflect what the model is about to do, not what it has written.

Nothing is generated or parsed, so there are no invalid answers and no retries. A move number must
be a single token: digits 1-9 (MiniBluff decisions have at most 6 legal moves).

**Reusing the shared start.** Every prompt in a game begins with the same rules and template
(330 of about 460 tokens for Qwen3 on mini6). The model's attention keys and values for that part
(its KV cache) are computed once per system prompt and copied for each decision, so a decision
only runs its own tokens. The result is the same computation; a test checks it against full
passes. If a prompt's tokens do not start with the saved ones, it gets a full pass instead.

**Pushing a thought (steering).** ``score_pushed`` adds a vector to the residual stream at one layer
and asks what the model would then do. The vector is added only at the last position, which no
earlier position can see, so the rest of the prompt is computed once and only the last token is
run again, one row of a batch per push: trying ten pushes costs little more than one decision.

**The logit lens.** ``lens`` reads each layer's state as if it were the last: the model's own final
norm and output matrix turn it into next-token probabilities. Early layers are not trained to be
read this way, so what they say there is a rough guide, not a thought in words.
"""

import copy
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
F16 = npt.NDArray[np.float16]

ANSWER_PREFIX = '{"choice": '
MAX_OPTIONS = 9


@dataclass(frozen=True)
class Scored:
    probs: F64
    """Probability of each legal move (1-based option i at index i - 1), summing to 1."""
    option_mass: float
    """Next-token probability held by the legal moves' digits before renormalising (near 1 if the
    model is following the answer format)."""
    hidden: F16
    """(layers + 1, hidden size): residual stream at the answer position, embeddings first."""


@dataclass(frozen=True)
class Push:
    """A vector added to the residual stream at the answer position, at one layer."""

    layer: int
    """Index into ``Scored.hidden``: 0 is the embeddings; the last layer cannot be pushed, since
    nothing reads it but the output."""
    vector: F32


@dataclass(frozen=True)
class Lens:
    """Every layer's state read as next-token probabilities."""

    tokens: tuple[tuple[str, ...], ...]
    """Per layer, the likeliest tokens, best first."""
    token_probs: F64
    """(layers + 1, top): their probabilities."""
    options: F64
    """(layers + 1, options): probability of each legal move's digit, not renormalised."""


class Chooser:
    def __init__(self, model: Any, tokenizer: Any, reuse_prefix: bool = True) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.digit_ids = [self._digit_id(i) for i in range(1, MAX_OPTIONS + 1)]
        self.reuse_prefix = reuse_prefix
        self._prefix: tuple[str, list[int], Any] | None = None
        """(system prompt, its shared token ids, their KV cache): one entry, the latest."""
        self.prefix_hits = 0

    def _digit_id(self, digit: int) -> int:
        """The token id of ``digit`` right after the answer prefix; refuses a tokenizer that
        would merge the digit with what comes before or split it."""
        before = self._ids(ANSWER_PREFIX)
        after = self._ids(ANSWER_PREFIX + str(digit))
        if after[: len(before)] != before or len(after) != len(before) + 1:
            raise ValueError(f"the digit {digit} is not one token after {ANSWER_PREFIX!r}")
        return after[-1]

    def _ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False).input_ids)

    def prompt_text(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return str(text) + ANSWER_PREFIX

    def score(self, system: str, user: str, num_options: int) -> Scored:
        _check_options(num_options)
        ids = self._ids(self.prompt_text(system, user))
        with torch.inference_mode():
            out = self._forward(system, ids)
        hidden = torch.stack([h[0, -1] for h in out.hidden_states])
        return self._scored(out.logits[0, -1], hidden, num_options)

    def score_pushed(
        self, system: str, user: str, num_options: int, pushes: Sequence[Push | None]
    ) -> list[Scored]:
        """The same decision under each push (None: left alone), in order."""
        _check_options(num_options)
        for push in pushes:
            self._check_push(push)
        ids = self._ids(self.prompt_text(system, user))
        with torch.inference_mode():
            cache = self._cache_before_last(system, ids)
            cache.batch_repeat_interleave(len(pushes))
            last = torch.tensor([ids[-1:]] * len(pushes), device=self.device)
            with self._pushing(pushes):
                out = self.model(last, cache=cache, output_hidden_states=True)
            hidden = torch.stack([h[:, -1] for h in out.hidden_states], dim=1)
            for row, push in enumerate(pushes):
                if push is not None:  # the layer's state is recorded before the push is added
                    hidden[row, push.layer] += self._vector(push)
        return [
            self._scored(out.logits[row, -1], hidden[row], num_options)
            for row in range(len(pushes))
        ]

    def lens(self, hidden: F16, num_options: int, top: int = 3) -> Lens:
        """``hidden`` as in ``Scored.hidden``. Its last layer is already normed by the model."""
        _check_options(num_options)
        with torch.inference_mode():
            states = torch.from_numpy(hidden).to(self.device, self.model.dtype)
            normed = torch.cat([self.model.model.norm(states[:-1]), states[-1:]])
            probs = torch.softmax(self.model.lm_head(normed).float(), dim=-1)
            best = probs.topk(top, dim=-1)
            options = probs[:, self.digit_ids[:num_options]]
        tokens = tuple(
            tuple(str(self.tokenizer.decode([i])) for i in row) for row in best.indices.tolist()
        )
        return Lens(tokens, best.values.cpu().double().numpy(), options.cpu().double().numpy())

    def _scored(self, last_logits: torch.Tensor, hidden: torch.Tensor, num_options: int) -> Scored:
        logits = last_logits.float().cpu().double()  # the Mac GPU has no float64
        logp = torch.log_softmax(logits, dim=0)
        option_logp = logp[self.digit_ids[:num_options]].numpy()
        mass = float(np.exp(option_logp).sum())
        probs: F64 = np.exp(option_logp - option_logp.max())
        probs /= probs.sum()
        return Scored(probs, mass, hidden.to(torch.float16).cpu().numpy())

    def _forward(self, system: str, ids: list[int]) -> Any:
        prefix = self._shared_prefix(system) if self.reuse_prefix else None
        if prefix is None or ids[: len(prefix[0])] != prefix[0] or len(ids) == len(prefix[0]):
            return self.model(self._tensor(ids), output_hidden_states=True, logits_to_keep=1)
        self.prefix_hits += 1
        shared, cache = prefix
        return self.model(
            self._tensor(ids[len(shared) :]),
            cache=copy.deepcopy(cache),  # a call must not extend the saved cache
            output_hidden_states=True,
            logits_to_keep=1,
        )

    def _cache_before_last(self, system: str, ids: list[int]) -> Any:
        """A fresh KV cache holding every prompt token but the last."""
        prefix = self._shared_prefix(system) if self.reuse_prefix else None
        if prefix is None or ids[: len(prefix[0])] != prefix[0] or len(ids) - 1 <= len(prefix[0]):
            return self.model(self._tensor(ids[:-1]), use_cache=True, logits_to_keep=1).cache
        self.prefix_hits += 1
        shared, cache = prefix
        rest = self._tensor(ids[len(shared) : -1])
        out = self.model(rest, cache=copy.deepcopy(cache), use_cache=True, logits_to_keep=1)
        return out.cache

    def _check_push(self, push: Push | None) -> None:
        if push is None:
            return
        blocks, size = self.model.config.num_hidden_layers, self.model.config.hidden_size
        if not 0 <= push.layer < blocks:
            raise ValueError(f"layer {push.layer} cannot be pushed: use 0 to {blocks - 1}")
        if push.vector.shape != (size,):
            raise ValueError(f"a push needs {size} numbers, got shape {push.vector.shape}")

    def _vector(self, push: Push) -> torch.Tensor:
        return torch.from_numpy(push.vector).to(self.device, self.model.dtype)

    @contextmanager
    def _pushing(self, pushes: Sequence[Push | None]) -> Iterator[None]:
        """While open, each row's push is added to what the block after its layer reads."""
        handles = []
        try:
            for layer in sorted({p.layer for p in pushes if p is not None}):
                rows = [i for i, p in enumerate(pushes) if p is not None and p.layer == layer]
                added = torch.stack([self._vector(p) for p in pushes if p and p.layer == layer])
                block = self.model.model.layers[layer]
                handles.append(block.register_forward_pre_hook(_adder(rows, added)))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _shared_prefix(self, system: str) -> tuple[list[int], Any]:
        """The tokens every prompt with this system prompt starts with, and their KV cache."""
        if self._prefix is None or self._prefix[0] != system:
            a, b = (self._ids(self.prompt_text(system, u)) for u in ("A", "B"))
            n = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
            shared = a[:n]
            cache = self.model(self._tensor(shared), use_cache=True).cache
            self._prefix = (system, shared, cache)
        return self._prefix[1], self._prefix[2]

    def _tensor(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor([ids], device=self.device)


def _check_options(num_options: int) -> None:
    if not 1 <= num_options <= MAX_OPTIONS:
        raise ValueError(f"{num_options} options: a single digit names 1 to {MAX_OPTIONS}")


def _adder(rows: list[int], added: torch.Tensor) -> Any:
    """A forward pre-hook that adds ``added[i]`` to batch row ``rows[i]`` at the last position."""

    def hook(_module: Any, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        hidden = args[0].clone()
        hidden[rows, -1] += added
        return (hidden, *args[1:])

    return hook
