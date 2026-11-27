"""Build auditable reference/base/adapter sheets; numeric differences are not style scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def dhash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return pixels[:, 1:] > pixels[:, :-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--adapted", required=True)
    parser.add_argument("--train-meta", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    samples = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    training_images = []
    seen_training_paths = set()
    for dataset in json.loads(Path(args.train_meta).read_text()).values():
        for line in Path(dataset["annotation"]).read_text().splitlines():
            record = json.loads(line)
            path = (Path(dataset["root"]) / record["image"]).resolve()
            if path in seen_training_paths:
                continue
            seen_training_paths.add(path)
            with Image.open(path) as image:
                training_images.append((str(path), dhash(image)))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records, sheets = [], []
    cell, row_height = 448, 486
    for offset in range(0, len(samples), 4):
        group = samples[offset : offset + 4]
        sheet = Image.new("RGB", (3 * cell, row_height * len(group) + 32), "white")
        draw = ImageDraw.Draw(sheet)
        for column, label in enumerate(("Held-out reference", "U1.6 base (same prompt/seed)", "U1.6 + trained LoRA")):
            draw.text((column * cell + 8, 8), label, fill="black")
        for row, sample in enumerate(group):
            base_path = Path(args.baseline) / f"{sample['id']}.png"
            adapted_path = Path(args.adapted) / f"{sample['id']}.png"
            base_meta = json.loads(base_path.with_suffix(".json").read_text())
            adapted_meta = json.loads(adapted_path.with_suffix(".json").read_text())
            if base_meta.get("sample") != sample or adapted_meta.get("sample") != sample:
                raise ValueError(f"Stale comparison sample for {sample['id']}")
            if base_meta.get("adapter") or base_meta.get("adapter_sha256"):
                raise ValueError("Baseline must not contain an adapter")
            if not adapted_meta.get("adapter") or not adapted_meta.get("adapter_sha256"):
                raise ValueError("Adapted render must identify its adapter and hash")
            if not base_meta.get("model_revision") or not adapted_meta.get("model_revision"):
                raise ValueError("Model revision is required for both renders")
            for path, metadata in ((base_path, base_meta), (adapted_path, adapted_meta)):
                if hashlib.sha256(path.read_bytes()).hexdigest() != metadata.get("image_sha256"):
                    raise ValueError(f"Image SHA256 mismatch: {path}")
            for key in (
                "sample",
                "model_path",
                "model_revision",
                "versions",
                "prompt_enhancement",
                "num_steps",
                "cfg_scale",
                "timestep_shift",
                "attn_backend",
            ):
                if base_meta[key] != adapted_meta[key]:
                    raise ValueError(f"Unmatched comparison settings for {sample['id']}: {key}")
            with Image.open(base_path) as img:
                base = img.convert("RGB")
            with Image.open(adapted_path) as img:
                adapted = img.convert("RGB")
            expected_size = (sample["width"], sample["height"])
            if base.size != expected_size or adapted.size != expected_size:
                raise ValueError("Comparison image dimensions must match the prompt's width and height")
            adapted_hash = dhash(adapted)
            nearest = min(training_images, key=lambda item: np.count_nonzero(adapted_hash != item[1]))
            records.append(
                {
                    "id": sample["id"],
                    "category": sample["category"],
                    "image_size": list(expected_size),
                    "baseline": str(base_path.resolve()),
                    "adapted": str(adapted_path.resolve()),
                    "mean_absolute_pixel_change": float(
                        np.abs(np.asarray(base, dtype=np.float32) - np.asarray(adapted, dtype=np.float32)).mean() / 255
                    ),
                    "nearest_training_image_by_dhash": nearest[0],
                    "nearest_training_dhash_distance": int(np.count_nonzero(adapted_hash != nearest[1])),
                }
            )
            panels = [None, base, adapted]
            if sample.get("reference_image"):
                with Image.open(sample["reference_image"]) as img:
                    panels[0] = img.convert("RGB")
            y = 32 + row * row_height
            for column, panel in enumerate(panels):
                if panel is not None:
                    sheet.paste(ImageOps.contain(panel, (cell, cell)), (column * cell, y))
                else:
                    draw.text((column * cell + 20, y + cell // 2), "Novel prompt / no reference image", fill="gray")
                draw.text((column * cell + 6, y + cell + 5), sample["id"], fill="black")
        path = output / f"comparison_{offset // 4 + 1:02d}.jpg"
        sheet.save(path, quality=94)
        sheets.append(str(path.resolve()))
    report = {
        "samples": records,
        "sheets": sheets,
        "visual_review_required": True,
        "scope": "Matched real 2K renders. Pixel changes measure adapter effect; dHash is a coarse copy-screen, not a style or memorization verdict.",
    }
    (output / "comparison_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"comparisons": len(records), "sheets": sheets}, indent=2))


if __name__ == "__main__":
    main()
