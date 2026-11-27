"""Render fixed prompts with the actual inference model, one worker per GPU."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--attn-backend", default="sdpa")
    args = parser.parse_args()
    if not 0 <= args.worker_index < args.workers:
        parser.error("worker-index must be in [0, workers)")
    samples = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("Evaluation prompt IDs must be unique")
    selected = list(enumerate(samples))[args.worker_index :: args.workers]
    if not selected:
        return

    import torch

    import sensenova_u1
    from examples.t2i.inference import SenseNovaU1T2I
    from sensenova_u1.utils.lora import load_and_merge_lora_weight_from_safetensors

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    sensenova_u1.set_attn_backend(args.attn_backend)
    loading_started = time.monotonic()
    print(f"LOADING_MODEL worker={args.worker_index}", flush=True)
    engine = SenseNovaU1T2I(args.model_path, device="cuda", dtype=torch.bfloat16, vram_mode="full")
    print(f"MODEL_READY seconds={time.monotonic() - loading_started:.1f}", flush=True)
    adapter_sha = None
    if args.adapter:
        adapter_sha = hashlib.sha256(Path(args.adapter).read_bytes()).hexdigest()
        engine.model = load_and_merge_lora_weight_from_safetensors(engine.model, args.adapter)
        print(f"ADAPTER_MERGED seconds={time.monotonic() - loading_started:.1f}", flush=True)
    revision_path = Path(args.model_path) / "source_revision.json"
    provenance = {
        "model_path": str(Path(args.model_path).resolve()),
        "model_revision": json.loads(revision_path.read_text()) if revision_path.exists() else None,
        "adapter": args.adapter,
        "adapter_sha256": adapter_sha,
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers")},
        "gpu": torch.cuda.get_device_name(0),
        "num_steps": args.num_steps,
        "cfg_scale": 4.0,
        "timestep_shift": 3.0,
        "attn_backend": args.attn_backend,
        "prompt_enhancement": False,
        "render_tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, sample in selected:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sample["id"]):
            raise ValueError("Unsafe prompt ID")
        width, height = sample.get("width"), sample.get("height")
        if any(type(edge) is not int or edge < 32 or edge % 32 for edge in (width, height)):
            raise ValueError("Evaluation width and height must be positive multiples of 32")
        if not 0.95 * 2048**2 <= width * height <= 1.05 * 2048**2:
            raise ValueError("Evaluation images must contain approximately 2048² pixels")
        started = time.monotonic()
        print(f"RENDERING {sample['id']} steps={args.num_steps}", flush=True)
        image = engine.generate(
            sample["prompt"],
            image_size=(width, height),
            cfg_scale=4.0,
            cfg_norm="none",
            timestep_shift=3.0,
            num_steps=args.num_steps,
            batch_size=1,
            seed=int(sample["seed"]),
            think_mode=False,
        )[0]
        if image.size != (width, height):
            raise RuntimeError(f"Unexpected output resolution: {image.size}")
        destination = output_dir / f"{sample['id']}.png"
        image.save(destination)
        metadata = {
            **provenance,
            "sample": sample,
            "index": index,
            "seconds": time.monotonic() - started,
            "image_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
        destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"RENDERED {sample['id']} {destination}", flush=True)


if __name__ == "__main__":
    main()
