#!/usr/bin/env python3
# Copyright (c) SenseNova contributors. Licensed under Apache-2.0.
"""Build T2I metadata from images and matching .txt captions, leaving the images in place."""

import argparse
import json
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--trigger_word", default="", help="Optional prefix or fallback for missing captions.")
    parser.add_argument("--dataset_name", default="lora_style")
    parser.add_argument("--repeat_time", type=int, default=1)
    args = parser.parse_args(argv)

    root = args.image_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if not root.is_dir() or root == output:
        parser.error("Choose an existing image directory and a separate output directory.")
    if not args.dataset_name.strip() or Path(args.dataset_name).name != args.dataset_name:
        parser.error("--dataset_name must be a single name without path separators.")
    if args.repeat_time < 1:
        parser.error("--repeat_time must be positive.")

    trigger = args.trigger_word.strip().rstrip(".").strip()
    records = []
    for image in sorted(root.rglob("*")):
        if image.suffix.lower() not in IMAGE_EXTENSIONS or not image.is_file():
            continue
        if root in output.parents and output in image.parents:
            continue
        sidecar = image.with_suffix(".txt")
        caption = sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else ""
        if not caption and not trigger:
            parser.error(f"Missing caption for {image}. Provide {sidecar.name} or --trigger_word.")
        if trigger and not caption.casefold().startswith(trigger.casefold()):
            caption = f"{trigger}. {caption}".strip()
        relative = image.relative_to(root).as_posix()
        records.append(
            {
                "id": relative,
                "image": relative,
                "conversations": [{"from": "human", "value": caption}, {"from": "gpt", "value": "<image>"}],
            }
        )
    if not records:
        parser.error(f"No images found under {root}.")

    output.mkdir(parents=True, exist_ok=True)
    annotation = output / "annotations.jsonl"
    with annotation.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    meta = {
        "root": str(root),
        "annotation": str(annotation),
        "length": len(records),
        "repeat_time": args.repeat_time,
        "task": "t2i",
    }
    path = output / f"{args.dataset_name}_meta.json"
    path.write_text(json.dumps({args.dataset_name: meta}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(records)} images, mm_data_path={path}")


if __name__ == "__main__":
    main()
