"""The local chooser: one forward pass gives each move's probability and every layer's state."""

import numpy as np
import pytest
import torch
from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

from bluffnash.probes.chooser import ANSWER_PREFIX, MAX_OPTIONS, Chooser

SYSTEM = "You play a card game."
USER = "Your legal moves:\n1. Pass\n2. Play\n3. Challenge\nReply with JSON only."


def test_option_probabilities_are_the_models_own(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    chooser = Chooser(tiny_qwen, tiny_tok)
    scored = chooser.score(SYSTEM, USER, num_options=3)

    text = tiny_tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tiny_tok(str(text) + ANSWER_PREFIX, add_special_tokens=False).input_ids
    with torch.inference_mode():
        logits = tiny_qwen(torch.tensor([ids])).logits[0, -1].double()
    digits = [tiny_tok.convert_tokens_to_ids(str(i)) for i in (1, 2, 3)]
    expected = torch.softmax(logits[digits], dim=0).numpy()

    assert scored.probs == pytest.approx(expected, abs=1e-5)
    assert scored.probs.sum() == pytest.approx(1.0)
    full = torch.softmax(logits, dim=0)[digits].sum().item()
    assert scored.option_mass == pytest.approx(full, abs=1e-5)


def test_hidden_states_are_every_layer_at_the_answer_position(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    scored = Chooser(tiny_qwen, tiny_tok).score(SYSTEM, USER, num_options=3)
    layers = tiny_qwen.config.num_hidden_layers + 1  # the embeddings, then each block's output
    assert scored.hidden.shape == (layers, tiny_qwen.config.hidden_size)
    assert scored.hidden.dtype == np.float16
    assert np.isfinite(scored.hidden).all()


def test_scoring_is_deterministic(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    chooser = Chooser(tiny_qwen, tiny_tok)
    a, b = chooser.score(SYSTEM, USER, 3), chooser.score(SYSTEM, USER, 3)
    assert np.array_equal(a.probs, b.probs)
    assert np.array_equal(a.hidden, b.hidden)


@pytest.mark.parametrize("num_options", [0, MAX_OPTIONS + 1])
def test_option_counts_a_single_digit_cannot_name_are_refused(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM, num_options: int
) -> None:
    with pytest.raises(ValueError, match="options"):
        Chooser(tiny_qwen, tiny_tok).score(SYSTEM, USER, num_options)


def test_reusing_the_shared_prompt_start_changes_nothing(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    """The rules part of every prompt is computed once and reused; the result must be what a full
    pass gives, call after call (the saved part must not be changed by a call)."""
    full = Chooser(tiny_qwen, tiny_tok, reuse_prefix=False)
    cached = Chooser(tiny_qwen, tiny_tok)
    for user in (USER, USER.replace("Pass", "Wait"), USER):
        a, b = full.score(SYSTEM, user, 3), cached.score(SYSTEM, user, 3)
        assert b.probs == pytest.approx(a.probs, abs=1e-5)
        assert np.allclose(b.hidden.astype(np.float32), a.hidden.astype(np.float32), atol=2e-3)
    assert cached.prefix_hits == 3
    other = cached.score("Different rules.", USER, 3)
    assert other.probs == pytest.approx(full.score("Different rules.", USER, 3).probs, abs=1e-5)
