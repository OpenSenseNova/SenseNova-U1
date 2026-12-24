"""Local text-to-image prompt enhancement with SenseNova-U1.6-PE-T2I."""

import gc
from pathlib import Path
from typing import Sequence

DEFAULT_PE_MODEL = "sensenova/SenseNova-U1.6-PE-T2I"
DEFAULT_PE_MAX_NEW_TOKENS = 4096
DEFAULT_PE_SEED = 42
DEFAULT_PE_TEMPERATURE = 1.0
DEFAULT_PE_TOP_K = 20
DEFAULT_PE_TOP_P = 0.95


def enhance_prompts(
    prompts: Sequence[str],
    model_path: str | Path = DEFAULT_PE_MODEL,
    *,
    device: str | None = None,
    max_new_tokens: int = DEFAULT_PE_MAX_NEW_TOKENS,
    seed: int = DEFAULT_PE_SEED,
    temperature: float = DEFAULT_PE_TEMPERATURE,
    top_k: int = DEFAULT_PE_TOP_K,
    top_p: float = DEFAULT_PE_TOP_P,
) -> list[str]:
    """Expand prompts with one model load, then release the model and its GPU cache."""
    if (
        max_new_tokens < 1
        or temperature <= 0
        or top_k < 0
        or not 0 < top_p <= 1
        or any(not isinstance(p, str) or not p.strip() for p in prompts)
    ):
        raise ValueError("Provide non-empty prompts and valid sampling parameters.")
    if not prompts:
        return []

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from packaging.version import Version

    if Version(transformers.__version__) < Version("5.2.0"):
        raise RuntimeError("Local Qwen3.5 prompt enhancement requires transformers>=5.2.0,<6. Run `uv sync --locked`.")
    path = Path(model_path).expanduser()
    if not path.is_dir():
        path = Path(snapshot_download(str(model_path)))
    system_prompt = (path / "system_prompt.txt").read_text(encoding="utf-8").strip()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    inputs = output = None
    enhanced = []
    try:
        eos = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        with torch.inference_mode():
            for prompt in prompts:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
                inputs = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
                ).to(device)
                torch.manual_seed(seed)
                output = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos,
                )
                tokens = output[0, inputs["input_ids"].shape[1] :].tolist()
                if not tokens or tokens[-1] not in eos:
                    raise RuntimeError("Incomplete prompt. Increase max_new_tokens when running pe.py.")
                text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                if not text:
                    raise RuntimeError("Prompt enhancement returned an empty prompt.")
                enhanced.append(text)
    finally:
        del model, inputs, output
        gc.collect()
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    return enhanced
