"""HF causal-LM loading and sampling (IO layer)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


@dataclass(frozen=True)
class Generation:
    """One sampled continuation."""

    prompt: str
    text: str
    token_ids: list[int]


def load_model(
    model_id: str, revision: str, device: str
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Load tokenizer + model at a pinned Hub revision (bf16 on GPU)."""
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype
    ).to(device)
    model.eval()
    return tok, model


@torch.inference_mode()
def sample(
    tok: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    prompts: list[str],
    max_new_tokens: int,
    seed: int,
) -> list[Generation]:
    """Sample one chat continuation per prompt (temperature 1)."""
    torch.manual_seed(seed)
    out = []
    for p in prompts:
        # transformers v5: apply_chat_template returns a BatchEncoding.
        enc = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id,
        )
        new = gen[0, enc["input_ids"].shape[1] :].tolist()
        out.append(
            Generation(p, tok.decode(new, skip_special_tokens=True), new)
        )
    return out
