"""The local chooser: one forward pass gives each move's probability and every layer's state."""

import numpy as np
import pytest
import torch
from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

from bluffnash.probes.chooser import ANSWER_PREFIX, MAX_OPTIONS, Chooser, Push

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


def _push(qwen: Qwen3ForCausalLM, layer: int, size: float) -> Push:
    rng = np.random.default_rng(layer)
    vector = rng.normal(size=qwen.config.hidden_size).astype(np.float32)
    return Push(layer, size * vector)


def test_no_push_gives_the_plain_score(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    chooser = Chooser(tiny_qwen, tiny_tok)
    plain = chooser.score(SYSTEM, USER, 3)
    for scored in chooser.score_pushed(SYSTEM, USER, 3, [None, _push(tiny_qwen, 1, 0.0)]):
        assert scored.probs == pytest.approx(plain.probs, abs=1e-5)
        assert scored.option_mass == pytest.approx(plain.option_mass, abs=1e-5)
        assert np.allclose(scored.hidden.astype(np.float32), plain.hidden, atol=2e-3)


def test_a_push_moves_its_layer_by_the_vector_and_only_later_layers_react(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    chooser = Chooser(tiny_qwen, tiny_tok)
    push = _push(tiny_qwen, 1, 2.0)
    before, after = chooser.score_pushed(SYSTEM, USER, 3, [None, push])
    moved = after.hidden.astype(np.float32) - before.hidden.astype(np.float32)
    assert np.allclose(moved[0], 0.0, atol=1e-6)
    assert np.allclose(moved[1], push.vector, atol=2e-2)
    assert np.abs(moved[2]).max() > 0.01
    assert not np.allclose(after.probs, before.probs, atol=1e-4)


def test_a_pushed_pass_is_what_the_model_computes_from_the_pushed_state(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    """Against an independent full pass with the vector added by hand at the last position."""
    push = _push(tiny_qwen, 1, 2.0)
    chooser = Chooser(tiny_qwen, tiny_tok)
    pushed = chooser.score_pushed(SYSTEM, USER, 3, [push])[0]

    def add(_module: object, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        hidden = args[0].clone()
        hidden[:, -1] += torch.from_numpy(push.vector)
        return (hidden, *args[1:])

    ids = tiny_tok(chooser.prompt_text(SYSTEM, USER), add_special_tokens=False).input_ids
    handle = tiny_qwen.model.layers[1].register_forward_pre_hook(add)
    try:
        with torch.inference_mode():
            logits = tiny_qwen(torch.tensor([ids])).logits[0, -1].double()
    finally:
        handle.remove()
    digits = [tiny_tok.convert_tokens_to_ids(str(i)) for i in (1, 2, 3)]
    assert pushed.probs == pytest.approx(torch.softmax(logits[digits], 0).numpy(), abs=1e-4)


def test_pushes_in_one_batch_do_not_touch_each_other_or_later_calls(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    chooser = Chooser(tiny_qwen, tiny_tok)
    pushes = [_push(tiny_qwen, 0, 1.0), None, _push(tiny_qwen, 1, 3.0)]
    together = chooser.score_pushed(SYSTEM, USER, 3, pushes)
    alone = [chooser.score_pushed(SYSTEM, USER, 3, [p])[0] for p in pushes]
    for a, b in zip(together, alone, strict=True):
        assert a.probs == pytest.approx(b.probs, abs=1e-5)
    plain = chooser.score(SYSTEM, USER, 3)  # the hooks are gone
    assert together[1].probs == pytest.approx(plain.probs, abs=1e-5)


def test_a_push_outside_the_model_is_refused(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    chooser = Chooser(tiny_qwen, tiny_tok)
    with pytest.raises(ValueError, match="layer"):
        chooser.score_pushed(SYSTEM, USER, 3, [_push(tiny_qwen, 2, 1.0)])
    with pytest.raises(ValueError, match="numbers"):
        chooser.score_pushed(SYSTEM, USER, 3, [Push(1, np.zeros(3, dtype=np.float32))])


def test_the_lens_ends_at_the_models_own_answer(
    tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    """At the last layer the lens is the model's real output, so its option probabilities must be
    the ones the move is drawn from."""
    chooser = Chooser(tiny_qwen, tiny_tok)
    scored = chooser.score(SYSTEM, USER, 3)
    lens = chooser.lens(scored.hidden, 3, top=2)
    assert len(lens.tokens) == len(scored.hidden)
    assert all(len(words) == 2 for words in lens.tokens)
    assert lens.options.shape == (len(scored.hidden), 3)
    last = lens.options[-1]
    assert last.sum() == pytest.approx(scored.option_mass, abs=1e-3)
    assert last / last.sum() == pytest.approx(scored.probs, abs=1e-3)
