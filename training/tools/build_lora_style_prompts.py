"""Publish held-out captions plus seed-matched novel and control style prompts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument(
        "--spec", type=Path, default=Path(__file__).resolve().parents[1] / "configs/lora/style_suite_prompts.json"
    )
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    path = args.data_root / "eval_prompts.jsonl"
    heldout = [row for row in read_jsonl(path) if row["category"] == "heldout_caption"]
    manifest = read_jsonl(args.data_root / "manifest.jsonl")
    val_paths = {str(Path(row["output_image"]).resolve()) for row in manifest if row["split"] == "val"}
    references = {str(Path(row["reference_image"]).resolve()) for row in heldout}
    if len(heldout) != 8 or len(references) != 8 or not references <= val_paths:
        raise ValueError("Expected eight distinct reference images from the held-out split")
    training_captions = {
        entry["value"]
        for row in read_jsonl(args.data_root / "train/annotations.jsonl")
        for entry in row["conversations"]
        if entry["from"] == "human"
    }
    prompts = heldout + [
        {**scenario, "id": f"{scenario['id']}_seed{index + 1}", "seed": seed}
        for scenario in spec["styles"][args.style]
        for index, seed in enumerate(spec["seeds"])
    ]
    counts = Counter(row["category"] for row in prompts)
    if counts != {"heldout_caption": 8, "novel_composition": 12, "no_style_control": 4}:
        raise ValueError(f"Unexpected evaluation split: {counts}")
    if len({row["id"] for row in prompts}) != len(prompts):
        raise ValueError("Evaluation IDs must be unique")
    for row in prompts:
        if row["prompt"] in training_captions:
            raise ValueError(f"Training caption leaked into evaluation: {row['id']}")
        width, height = row["width"], row["height"]
        if width % 32 or height % 32 or not 0.97 * 2048**2 <= width * height <= 2048**2:
            raise ValueError(f"Unexpected native-area dimensions: {row['id']}")
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(payload)
    temporary.replace(path)
    report_path = args.data_root / "dataset_report.json"
    report = json.loads(report_path.read_text())
    report.update(
        evaluation_prompt_count=len(prompts),
        evaluation_prompt_categories=dict(counts),
        evaluation_prompt_source=str(args.spec.resolve()),
        evaluation_prompt_spec_sha256=hashlib.sha256(args.spec.read_bytes()).hexdigest(),
        evaluation_prompts_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        evaluation_seeds=spec["seeds"],
        evaluation_limitation="Two seeds per novel/control prompt test repeatability on these cases, not population-level reliability.",
    )
    report["limitations"] = [item for item in report["limitations"] if not item.startswith("Default prompts contain")]
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(report_path)
    print(json.dumps({"style": args.style, "prompts": len(prompts), "categories": counts, "path": str(path)}))


if __name__ == "__main__":
    main()
