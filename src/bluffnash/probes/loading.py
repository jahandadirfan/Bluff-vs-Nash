"""Load the local model behind a ``Chooser``. Kept apart from the chooser so that code which only
needs its types does not import transformers' model classes."""

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bluffnash.probes.chooser import Chooser

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_chooser(
    model: str,
    revision: str,
    dtype: str,
    device: str,
    reuse_prefix: bool = True,
    local_only: bool = False,
) -> Chooser:
    """``local_only`` refuses to download: it raises OSError if the model is not on disk yet."""
    tok = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=local_only)
    net: Any = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=DTYPES[dtype], local_files_only=local_only
    )
    return Chooser(net.to(device).eval(), tok, reuse_prefix=reuse_prefix)
