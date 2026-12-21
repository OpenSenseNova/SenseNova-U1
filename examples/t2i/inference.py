from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

import sensenova_u1
from sensenova_u1.prompt_enhance import DEFAULT_PE_MODEL
from sensenova_u1.utils import (
    DEFAULT_FAST_ACTIVATION_RESERVE_GIB,
    DEFAULT_FAST_VRAM_FRACTION,
    DEFAULT_FAST_VRAM_HEADROOM_GIB,
    DEFAULT_IMAGE_PATCH_SIZE,
    DEFAULT_VRAM_MODE,
    InferenceProfiler,
    add_offload_args,
    best_available_device,
    load_and_merge_lora_weight_from_safetensors,
    load_model_and_tokenizer_for_format,
    make_offload_ctx,
    vram_mode_keeps_generation_resident,
    vram_mode_to_prefetch_count,
)
from sensenova_u1.utils.resolutions import (
    add_resolution_args,
    calculate_image_size,
    print_output_size,
    resolve_cli_image_size,
)

NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)

DEFAULT_SEED = 42


def _denorm(x: torch.Tensor) -> torch.Tensor:
    """Invert the (img - mean) / std normalization back to [0, 1]."""
    mean = torch.tensor(NORM_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def _to_pil(batch: torch.Tensor) -> list[Image.Image]:
    """Convert a [B, 3, H, W] float tensor in normalized space to a list of PIL images."""
    arr = _denorm(batch.float()).permute(0, 2, 3, 1).cpu().numpy()
    arr = (arr * 255.0).round().astype(np.uint8)
    return [Image.fromarray(a) for a in arr]


class SenseNovaU1T2I:
    """Thin wrapper around ``AutoModel.from_pretrained``.

    Because ``sensenova_u1`` has already registered the config / model with
    transformers at import time, no ``trust_remote_code=True`` is needed.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_format: str = "auto",
        gguf_checkpoint: str | None = None,
        vram_mode: str = DEFAULT_VRAM_MODE,
        device_map: str | None = None,
        max_memory: str | None = None,
        fast_vram_fraction: float = DEFAULT_FAST_VRAM_FRACTION,
        fast_vram_headroom_gib: float = DEFAULT_FAST_VRAM_HEADROOM_GIB,
        fast_activation_reserve_gib: float = DEFAULT_FAST_ACTIVATION_RESERVE_GIB,
        fast_vram_budget_gib: float | None = None,
    ) -> None:
        self.device = device
        self._last_think_text: str = ""
        self.vram_mode = vram_mode
        self.prefetch_count = vram_mode_to_prefetch_count(vram_mode)
        self.fast_vram_fraction = fast_vram_fraction
        self.fast_vram_headroom_gib = fast_vram_headroom_gib
        self.fast_activation_reserve_gib = fast_activation_reserve_gib
        self.fast_vram_budget_gib = fast_vram_budget_gib
        self.model, self.tokenizer = load_model_and_tokenizer_for_format(
            model_path,
            model_format=model_format,
            dtype=dtype,
            device=device,
            gguf_checkpoint=gguf_checkpoint,
            for_offload=self.prefetch_count > 0,
            device_map=device_map,
            max_memory=max_memory,
        )

    def _offload_ctx(self):
        """Wrap ``self.model`` for layer offload, or pass through when off."""
        return make_offload_ctx(
            self.model,
            self.prefetch_count,
            self.device,
            keep_generation_resident=vram_mode_keeps_generation_resident(self.vram_mode),
            fast_vram_fraction=self.fast_vram_fraction,
            fast_vram_headroom_gib=self.fast_vram_headroom_gib,
            fast_activation_reserve_gib=self.fast_activation_reserve_gib,
            fast_vram_budget_gib=self.fast_vram_budget_gib,
        )

    @property
    def last_think_text(self) -> str:
        """Raw decoder output inside ``<think>...</think>`` (T2I think mode only)."""
        return self._last_think_text

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        image_size: tuple[int, int] = calculate_image_size(),
        cfg_scale: float = 4.0,
        cfg_norm: str = "none",
        timestep_shift: float = 3.0,
        cfg_interval: tuple[float, float] = (0.0, 1.0),
        num_steps: int = 50,
        batch_size: int = 1,
        seed: int = 0,
        think_mode: bool = False,
        cfg_batching: bool = True,
    ) -> list[Image.Image]:
        with self._offload_ctx() as offloaded:
            out = offloaded.t2i_generate(
                self.tokenizer,
                prompt,
                image_size=image_size,
                cfg_scale=cfg_scale,
                cfg_norm=cfg_norm,
                timestep_shift=timestep_shift,
                cfg_interval=cfg_interval,
                num_steps=num_steps,
                batch_size=batch_size,
                seed=seed,
                think_mode=think_mode,
                cfg_batching=cfg_batching,
            )
        if think_mode:
            tensor, think_text = out
            self._last_think_text = think_text
        else:
            tensor = out
            self._last_think_text = ""
        return _to_pil(tensor)


def _resolve_size(sample: dict, default_width: int, default_height: int) -> tuple[int, int]:
    """Pick output (W, H) for a sample.

    If the sample JSON provides ``width`` and ``height`` they take precedence.
    Otherwise use the CLI output size.
    """
    if "width" in sample and "height" in sample:
        return int(sample["width"]), int(sample["height"])
    return default_width, default_height


def _save_images(
    images: Sequence[Image.Image],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(images) == 1:
        images[0].save(out_path)
        print(f"[saved] {out_path}")
        return
    for i, img in enumerate(images):
        p = out_path.with_name(f"{out_path.stem}_{i}{out_path.suffix}")
        img.save(p)
        print(f"[saved] {p}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T2I inference for SenseNova-U1.")
    p.add_argument(
        "--model_path",
        required=True,
        help="HuggingFace Hub id (e.g. sensenova/SenseNova-U1-8B-MoT) or a local path.",
    )
    p.add_argument(
        "--lora_path",
        required=False,
        default=None,
        help="Local path to a LoRA .safetensors file (download Hub weights first).",
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="Generate from a single prompt.")
    src.add_argument(
        "--jsonl",
        help='JSONL file, one sample per line. Required: {"prompt": ...}. '
        'Optional: {"width": W, "height": H, "seed": S}. '
        "A width and height pair overrides the CLI output size for that sample.",
    )

    p.add_argument("--output", default="output.png", help="Output path when using --prompt.")
    p.add_argument("--output_dir", default="outputs", help="Output directory when using --jsonl.")

    add_resolution_args(p)
    p.add_argument("--cfg_scale", type=float, default=4.0)
    p.add_argument(
        "--no_cfg_batching",
        action="store_true",
        help="Run CFG branches serially to minimize activation memory or reproduce the serial path.",
    )
    p.add_argument(
        "--cfg_norm",
        default="none",
        choices=["none", "global", "channel", "cfg_zero_star"],
        help=(
            "Classifier-free guidance rescaling mode. 'none' (default) is classical CFG;"
            "'global'/'channel' rescale the CFG output back to the conditional norm (globally / per-channel);"
            "'cfg_zero_star' is CFG-Zero*-style guidance."
        ),
    )
    p.add_argument("--timestep_shift", type=float, default=3.0)
    p.add_argument(
        "--cfg_interval",
        type=float,
        nargs=2,
        default=[0.0, 1.0],
        metavar=("LO", "HI"),
    )
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            f"Random seed for reproducible sampling (default: {DEFAULT_SEED}). "
            "In --jsonl mode, a per-sample `seed` field in the JSONL overrides this."
        ),
    )

    p.add_argument(
        "--device",
        default=str(best_available_device()),
        help="Compute device, e.g. 'cuda', 'cuda:0', 'xpu', 'xpu:0', 'cpu'. Defaults to the best available accelerator.",
    )
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    p.add_argument(
        "--model_format",
        default="auto",
        choices=["auto", "bf16", "fp8", "int8-convrot", "gguf"],
        help=(
            "Native checkpoint format. 'auto' detects the SenseNova native INT8/FP8 metadata "
            "and leaves ordinary HF/Safetensors checkpoints on the standard loader."
        ),
    )
    add_offload_args(p)
    p.add_argument(
        "--gguf_checkpoint",
        default=None,
        help=(
            "Optional path to a .gguf quantized checkpoint. When set, the dequantizing "
            "diffusers GGUF Linear layer is used instead of safetensors weights. "
            "Requires the [gguf] extra (gguf>=0.10.0, diffusers>=0.30.0)."
        ),
    )
    p.add_argument(
        "--attn_backend",
        default="auto",
        choices=["auto", "flash", "sdpa"],
        help=(
            "Attention kernel used by the Qwen3 layers. "
            "'auto' picks flash-attn when it's importable and falls back to SDPA "
            "otherwise. 'flash' hard-requires flash-attn; 'sdpa' forces torch SDPA "
            "even when flash-attn is installed (useful for A/B-ing outputs)."
        ),
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help=(
            "Print timing and CUDA memory stats: model load time, average "
            "per-image generation time, peak GPU memory, and the same time "
            f"normalized per image token (patch size = {DEFAULT_IMAGE_PATCH_SIZE})."
        ),
    )

    p.add_argument(
        "--enhance",
        nargs="?",
        const=True,
        metavar="MODEL_PATH",
        help=(
            "Expand prompts locally with SenseNova-U1.6-PE-T2I before loading the image model. "
            "A local PE directory or Hugging Face model ID overrides U1_ENHANCE_BACKEND. "
            "See docs/prompt_enhancement.md for optional API backends."
        ),
    )
    p.add_argument(
        "--print_enhance",
        action="store_true",
        help="With --enhance: also print the enhanced prompt for debugging.",
    )
    p.add_argument(
        "--think",
        action="store_true",
        help=(
            "Enable T2I reasoning (think) mode: the model first generates a "
            "<think>...</think> block, then runs image generation."
        ),
    )
    p.add_argument(
        "--think_output",
        type=str,
        default=None,
        help=(
            "When using --prompt with --think: path to save the reasoning text."
            "Default: ``<output_stem>.think.txt`` next to --output."
        ),
    )
    p.add_argument(
        "--print_think",
        action="store_true",
        help="With --think: also print the reasoning block to stdout.",
    )

    args = p.parse_args()
    args.image_size = resolve_cli_image_size(p, args)
    return args


def _enhance_prompts(args: argparse.Namespace, prompts: list[str]) -> list[str]:
    if not args.enhance:
        return prompts
    import asyncio
    import os

    from sensenova_u1.prompt_enhance import PromptEnhancer, enhance_prompts

    backend = (os.getenv("U1_ENHANCE_BACKEND") or "local").lower()
    model_path = None if args.enhance is True else args.enhance
    if model_path is not None or backend == "local":
        enhanced = enhance_prompts(prompts, model_path or DEFAULT_PE_MODEL, device=args.device)
    else:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

        async def expand():
            enhancer = PromptEnhancer.from_env(backend=backend)
            try:
                return [await enhancer.aenhance(prompt) for prompt in prompts]
            finally:
                await enhancer.aclose()

        enhanced = asyncio.run(expand())
    if args.print_enhance:
        for prompt, result in zip(prompts, enhanced, strict=True):
            print(f"[enhance] original : {prompt}")
            print(f"[enhance] enhanced : {result}")
    return enhanced


def main() -> None:
    args = parse_args()
    if args.prompt is not None:
        samples = [{"prompt": args.prompt}]
    else:
        with open(args.jsonl, encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]
    prompts = _enhance_prompts(args, [sample["prompt"] for sample in samples])
    for sample, prompt in zip(samples, prompts, strict=True):
        sample["prompt"] = prompt
    width, height = args.image_size or calculate_image_size()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    sensenova_u1.set_attn_backend(args.attn_backend)
    print(f"[attn] backend={args.attn_backend!r} (effective={sensenova_u1.effective_attn_backend()!r})")

    profiler = InferenceProfiler(
        enabled=args.profile,
        device=args.device,
        config={
            "vram_mode": args.vram_mode,
            "fast_vram_fraction": args.fast_vram_fraction,
            "fast_vram_headroom_gib": args.fast_vram_headroom_gib,
            "fast_activation_reserve_gib": args.fast_activation_reserve_gib,
            "fast_vram_budget_gib": args.fast_vram_budget_gib,
            "attn_backend": sensenova_u1.effective_attn_backend(),
            "dtype": args.dtype,
            "model_format": args.model_format,
            "gguf": args.gguf_checkpoint,
        },
    )
    with profiler.time_load():
        engine = SenseNovaU1T2I(
            args.model_path,
            device=args.device,
            dtype=dtype,
            model_format=args.model_format,
            gguf_checkpoint=args.gguf_checkpoint,
            vram_mode=args.vram_mode,
            device_map=args.device_map,
            max_memory=args.max_memory,
            fast_vram_fraction=args.fast_vram_fraction,
            fast_vram_headroom_gib=args.fast_vram_headroom_gib,
            fast_activation_reserve_gib=args.fast_activation_reserve_gib,
            fast_vram_budget_gib=args.fast_vram_budget_gib,
        )
    if args.lora_path is not None:
        print(f"load lora {args.lora_path}")
        engine.model = load_and_merge_lora_weight_from_safetensors(engine.model, args.lora_path)

    cfg_interval = tuple(args.cfg_interval)

    if args.prompt is not None:
        prompt = samples[0]["prompt"]
        print_output_size(width, height)
        with profiler.time_generate(width, height, args.batch_size):
            images = engine.generate(
                prompt,
                image_size=(width, height),
                cfg_scale=args.cfg_scale,
                cfg_norm=args.cfg_norm,
                timestep_shift=args.timestep_shift,
                cfg_interval=cfg_interval,
                num_steps=args.num_steps,
                batch_size=args.batch_size,
                seed=args.seed,
                think_mode=args.think,
                cfg_batching=not args.no_cfg_batching,
            )
        _save_images(images, Path(args.output))
        if args.think:
            think_path = Path(args.think_output) if args.think_output else Path(args.output).with_suffix(".think.txt")
            think_path.parent.mkdir(parents=True, exist_ok=True)
            think_path.write_text(engine.last_think_text, encoding="utf-8")
            print(f"[saved] {think_path}")
            if args.print_think:
                print("--- think ---")
                print(engine.last_think_text)
                print("--- end think ---")
        profiler.report()
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from tqdm import tqdm
    except ImportError:

        def tqdm(x, **_kw):  # type: ignore[no-redef]
            return x

    for i, sample in enumerate(tqdm(samples, desc="T2I")):
        w, h = _resolve_size(sample, width, height)
        seed_i = int(sample.get("seed", args.seed))
        think_i = bool(sample["think"]) if "think" in sample else args.think
        prompt = sample["prompt"]
        print_output_size(w, h, sample_number=i + 1)
        with profiler.time_generate(w, h, 1):
            images = engine.generate(
                prompt,
                image_size=(w, h),
                cfg_scale=args.cfg_scale,
                cfg_norm=args.cfg_norm,
                timestep_shift=args.timestep_shift,
                cfg_interval=cfg_interval,
                num_steps=args.num_steps,
                batch_size=1,
                seed=seed_i,
                think_mode=think_i,
                cfg_batching=not args.no_cfg_batching,
            )
        tag = sample.get("type")
        stem = f"{i + 1:04d}" + (f"_{tag}" if tag else "") + f"_{w}x{h}.png"
        images[0].save(out_dir / stem)
        if think_i:
            think_stem = stem.replace(".png", ".think.txt")
            (out_dir / think_stem).write_text(engine.last_think_text, encoding="utf-8")
            if args.print_think:
                print(f"[think] sample {i + 1} -> {think_stem}")

    profiler.report()


if __name__ == "__main__":
    main()
