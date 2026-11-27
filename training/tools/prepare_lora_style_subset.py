#!/usr/bin/env python3
"""Sample unique style images and keep every language in one train/validation split.

Images retain their original aspect ratio and resolution. RGB sources without
EXIF rotation are symlinked by default; other modes are normalized to visible
RGB pixels without resizing. Generation-size selection belongs to the training
and inference native-resolution policy, not to this sampling tool.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(image):
    digest = hashlib.sha256(f"RGB:{image.width}x{image.height}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def annotation_order_seed(seed, split):
    return seed + {"train": 200000, "val": 300000}[split]


def shuffle_annotations(rows, seed, split):
    """Mix languages and paired captions before the loader's fixed sharding.

    Sorting by stable record ID makes this repeatable even when republishing
    already shuffled annotations. Image sampling uses a separate random stream.
    """
    ordered = sorted(rows, key=lambda row: row["id"])
    random.Random(annotation_order_seed(seed, split)).shuffle(ordered)
    return ordered


def read_sources(meta_paths):
    """Index captions only; no source images are decoded during indexing."""
    sources, inventories, excluded = {}, [], []
    for meta_path in sorted({Path(path).expanduser().resolve() for path in meta_paths}):
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError(f"Expected nonempty dataset metadata: {meta_path}")
        for subset, config in sorted(metadata.items()):
            root = Path(config["root"]).expanduser()
            if not root.is_absolute():
                root = meta_path.parent / root
            annotation = Path(config["annotation"]).expanduser()
            if not annotation.is_absolute():
                annotation = meta_path.parent / annotation
            annotation = annotation.resolve()
            count, retained = 0, 0
            with annotation.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    count += 1
                    provenance = {
                        "meta": str(meta_path),
                        "subset": subset,
                        "annotation": str(annotation),
                        "line": line_number,
                    }
                    image = row.get("image")
                    if isinstance(image, list) and len(image) == 1:
                        image = image[0]
                    human = [
                        entry.get("value", "") for entry in row.get("conversations", []) if entry.get("from") == "human"
                    ]
                    if not isinstance(image, str) or not image:
                        excluded.append(dict(provenance, reason="not_single_image", source_record=row))
                        continue
                    if len(human) != 1 or not isinstance(human[0], str) or not human[0].strip():
                        excluded.append(dict(provenance, reason="not_single_nonempty_caption", source_record=row))
                        continue
                    # Absolute image paths override root; symlink aliases share
                    # an identity after resolution, before expensive decoding.
                    path = str((root / image).resolve())
                    language = str(config.get("language", row.get("language", "und")))
                    record = dict(provenance, language=language, caption=human[0].strip(), source_record=row)
                    sources.setdefault(path, []).append(record)
                    retained += 1
            inventories.append(
                {
                    "meta": str(meta_path),
                    "meta_sha256": file_sha256(meta_path),
                    "subset": subset,
                    "annotation": str(annotation),
                    "annotation_sha256": file_sha256(annotation),
                    "declared_length": config.get("length"),
                    "actual_records": count,
                    "retained_records": retained,
                }
            )
    for records in sources.values():
        records.sort(key=lambda row: (row["language"], row["caption"], row["annotation"], row["line"]))
    return sources, inventories, excluded


def decode_source(path):
    raw = Path(path).read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        mode, source_size = source.mode, list(source.size)
        orientation = source.getexif().get(274, 1)
        transparent = source.convert("RGBA").getchannel("A").getextrema()[0] < 255
        rotated = ImageOps.exif_transpose(source)
        rgba = rotated.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return image, {
        "source_sha256": source_hash,
        "source_size": source_size,
        "source_mode": mode,
        "exif_orientation": orientation,
        "had_transparency": transparent,
        "canonical_rgb_sha256": pixel_sha256(image),
        "can_reuse_source": mode == "RGB" and orientation in (None, 1),
    }


def caption_records(records, prefix):
    """Retain all captions but avoid training twice on identical language/text."""
    seen, captions = set(), []
    for record in records:
        key = (record["language"], record["caption"])
        if key in seen:
            continue
        seen.add(key)
        prompt = f"{prefix.strip()} {record['caption']}".strip() if prefix else record["caption"]
        captions.append({"language": record["language"], "caption": prompt, "original_caption": record["caption"]})
    return captions


def evaluation_prompts(args, manifest):
    if args.eval_prompts_jsonl:
        rows = [
            json.loads(line)
            for line in Path(args.eval_prompts_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        heldout = [row for row in manifest if row["split"] == "val"][:8]
        rows = []
        for index, row in enumerate(heldout):
            preferred = "zh" if index % 2 == 0 else "en"
            caption = next((value for value in row["captions"] if value["language"] == preferred), row["captions"][0])
            rows.append(
                {
                    "id": f"heldout_{index:02d}_{caption['language']}",
                    "category": "heldout_caption",
                    "prompt": caption["caption"],
                    "seed": args.seed + 100000 + index,
                    "reference_image": row["output_image"],
                    "source_image": row["source"],
                    "source_width": row["output_size"][0],
                    "source_height": row["output_size"][1],
                    "language": caption["language"],
                }
            )
            if row.get("native_target_size"):
                rows[-1].update(width=row["native_target_size"][0], height=row["native_target_size"][1])
    if not rows:
        raise ValueError("Evaluation prompts must not be empty")
    seen = set()
    for row in rows:
        identifier = row.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier in seen:
            raise ValueError(f"Invalid or duplicate evaluation prompt ID: {identifier}")
        seen.add(identifier)
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"Missing evaluation prompt: {identifier}")
        if not isinstance(row.get("seed"), int) or isinstance(row["seed"], bool):
            raise ValueError(f"Evaluation seed must be an integer: {identifier}")
        if "width" in row or "height" in row:
            if not all(
                isinstance(row.get(key), int) and row[key] > 0 and row[key] % 32 == 0 for key in ("width", "height")
            ):
                raise ValueError(f"Explicit evaluation width/height must be positive multiples of 32: {identifier}")
    return rows


def build_dataset(args, native_resizer=None):
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise ValueError(f"Choose a fresh output directory: {output}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.dataset_name):
        raise ValueError("dataset-name must contain only ASCII letters, digits, underscores or hyphens")
    if min(args.train_count, args.validation_count, args.repeat_time) <= 0:
        raise ValueError("train-count, validation-count and repeat-time must be positive")
    if not 0 <= args.contact_sheet_count <= 64:
        raise ValueError("contact-sheet-count must be between 0 and 64")
    if args.target_pixels is not None:
        if args.target_pixels < 32 * 32 or not 0 < args.min_pixel_ratio <= 1:
            raise ValueError("target-pixels must be at least 1024 and min-pixel-ratio must be in (0, 1]")
        if native_resizer is None:
            # Reuse exactly the native-resolution training policy. Import only
            # when requested, so pure sampling needs Pillow and the stdlib.
            from sensenovavl.data.dataset import smart_resize

            native_resizer = smart_resize
    sources, inventories, row_exclusions = read_sources(args.input_meta)
    candidates = sorted(sources)
    random.Random(args.seed).shuffle(candidates)
    wanted = args.train_count + args.validation_count
    if len(candidates) < wanted:
        raise ValueError(f"Need {wanted} unique source paths, found only {len(candidates)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    # mkdtemp uses 0700; the finished dataset must be traversable by SCO's
    # mapped worker UID, without changing any existing parent permissions.
    staging.chmod(0o755)
    manifest, rejected, annotations = [], [], {"train": [], "val": []}
    seen_pixels, source_paths_seen, previews = {}, set(), []
    decoded = 0
    try:
        for candidate_index, path in enumerate(candidates):
            if len(manifest) == wanted:
                break
            source_paths_seen.add(path)
            try:
                image, details = decode_source(path)
                decoded += 1
            except (OSError, ValueError) as error:
                rejected.append(
                    {
                        "source": path,
                        "candidate_index": candidate_index,
                        "reason": "unreadable_or_invalid_image",
                        "error": str(error),
                    }
                )
                continue
            pixel_hash = details["canonical_rgb_sha256"]
            if pixel_hash in seen_pixels:
                rejected.append(
                    {
                        "source": path,
                        "candidate_index": candidate_index,
                        "reason": "duplicate_visible_pixels",
                        "duplicate_of": seen_pixels[pixel_hash],
                        "source_sha256": details["source_sha256"],
                        "canonical_rgb_sha256": pixel_hash,
                    }
                )
                image.close()
                continue
            seen_pixels[pixel_hash] = path
            index = len(manifest)
            split = "train" if index < args.train_count else "val"
            identifier = f"{args.dataset_name}_{index:04d}_{pixel_hash[:12]}"
            suffix = Path(path).suffix if details["can_reuse_source"] else ".png"
            filename = identifier + suffix
            relative = Path(split) / "images" / filename
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if details["can_reuse_source"]:
                if args.copy_images:
                    shutil.copyfile(path, destination)
                    operation = "copy_original_bytes"
                else:
                    destination.symlink_to(path)
                    operation = "symlink_original_bytes"
                output_hash = details["source_sha256"]
            else:
                image.save(destination, compress_level=3)
                output_hash = file_sha256(destination)
                operation = "exif_transpose_alpha_on_white_rgb_no_resize"
            captions = caption_records(sources[path], args.caption_prefix)
            row = {
                "id": identifier,
                "source": path,
                "split": split,
                "candidate_index": candidate_index,
                **details,
                "output_image": str(output / relative),
                "output_sha256": output_hash,
                "output_size": list(image.size),
                "output_pixel_sha256": pixel_hash,
                "operation": operation,
                "resized": False,
                "cropped": False,
                "padded": False,
                "captions": captions,
                "source_records": sources[path],
            }
            if args.target_pixels is not None:
                target_height, target_width = native_resizer(
                    image.height,
                    image.width,
                    factor=32,
                    min_pixels=int(args.min_pixel_ratio * args.target_pixels),
                    max_pixels=args.target_pixels,
                )
                row["native_target_size"] = [target_width, target_height]
            manifest.append(row)
            for caption_index, caption in enumerate(captions):
                language_id = re.sub(r"[^A-Za-z0-9_-]", "_", caption["language"])
                annotations[split].append(
                    {
                        "id": f"{identifier}_{language_id}_{caption_index}",
                        "image": filename,
                        "width": image.width,
                        "height": image.height,
                        "language": caption["language"],
                        "conversations": [
                            {"from": "human", "value": caption["caption"]},
                            {"from": "gpt", "value": "<image>"},
                        ],
                    }
                )
            # Show an equal train/val allocation when enough examples exist.
            quota = (
                args.contact_sheet_count // 2
                if split == "train"
                else args.contact_sheet_count - args.contact_sheet_count // 2
            )
            if sum(preview[0] == split for preview in previews) < quota:
                image.thumbnail((252, 252), Image.Resampling.LANCZOS)
                previews.append((split, identifier, image.copy()))
            image.close()
        if len(manifest) != wanted:
            raise ValueError(f"Needed {wanted} distinct decodable images; retained {len(manifest)} after exclusions")
        prompts = evaluation_prompts(args, manifest)
        for split, rows in annotations.items():
            rows = shuffle_annotations(rows, args.seed, split)
            annotations[split] = rows
            annotation_path = Path(split) / "annotations.jsonl"
            write_jsonl(staging / annotation_path, rows)
            write_json(
                staging / f"{split}_meta.json",
                {
                    f"{args.dataset_name}_{split}": {
                        "root": str(output / split / "images"),
                        "annotation": str(output / annotation_path),
                        "length": len(rows),
                        "repeat_time": args.repeat_time if split == "train" else 1,
                        "task": "t2i",
                    }
                },
            )
        write_jsonl(staging / "manifest.jsonl", manifest)
        write_jsonl(staging / "excluded_candidates.jsonl", rejected)
        write_jsonl(staging / "excluded_records.jsonl", row_exclusions)
        # The complete input caption-to-image mapping includes unselected rows;
        # it makes bilingual grouping and all original metadata auditable.
        write_jsonl(
            staging / "source_index.jsonl",
            ({"source": path, "source_records": sources[path]} for path in sorted(sources)),
        )
        write_jsonl(staging / "eval_prompts.jsonl", prompts)
        if previews:
            sheet = Image.new("RGB", (8 * 260, math.ceil(len(previews) / 8) * 286), "#eeeeee")
            draw = ImageDraw.Draw(sheet)
            for index, (split, identifier, preview) in enumerate(previews):
                x, y = index % 8 * 260, index // 8 * 286
                sheet.paste(preview, (x + (260 - preview.width) // 2, y))
                draw.text((x + 4, y + 254), f"{split}: {identifier[:35]}", fill="blue" if split == "val" else "black")
                preview.close()
            sheet.save(staging / "source_contact_sheet.jpg", quality=92)
        split_counts = {split: sum(row["split"] == split for row in manifest) for split in annotations}
        report = {
            "dataset_name": args.dataset_name,
            "output_dir": str(output),
            "seed": args.seed,
            "source_inventory": inventories,
            "source_unique_paths": len(sources),
            "source_caption_records": sum(len(rows) for rows in sources.values()),
            "selection": "sorted canonical paths shuffled with Python random.Random(seed); first valid unique RGB pixel hashes",
            "requested_unique_images": {"train": args.train_count, "val": args.validation_count},
            "split_counts": split_counts,
            "annotation_counts": {split: len(rows) for split, rows in annotations.items()},
            "annotation_order_strategy": "stable record IDs sorted then shuffled once with independent Python random.Random(order_seed) streams per split; no runtime shuffle assumed",
            "annotation_order": {
                split: {
                    "order_seed": annotation_order_seed(args.seed, split),
                    "sha256": file_sha256(staging / split / "annotations.jsonl"),
                }
                for split in annotations
            },
            "caption_language_counts": {
                split: dict(Counter(row["language"] for row in rows)) for split, rows in annotations.items()
            },
            "candidate_paths_visited": len(source_paths_seen),
            "candidate_images_decoded": decoded,
            "excluded_candidate_count": len(rejected),
            "excluded_record_count": len(row_exclusions),
            "selected_source_dimensions": dict(
                Counter(f"{row['source_size'][0]}x{row['source_size'][1]}" for row in manifest)
            ),
            "selected_output_dimensions": dict(
                Counter(f"{row['output_size'][0]}x{row['output_size'][1]}" for row in manifest)
            ),
            "operations": dict(Counter(row["operation"] for row in manifest)),
            "image_resize_policy": "source_resolution_and_aspect_ratio_preserved; downstream native-resolution policy required",
            "native_target_policy": {
                "implementation": "sensenovavl.data.dataset.smart_resize",
                "factor": 32,
                "min_pixels": int(args.min_pixel_ratio * args.target_pixels),
                "max_pixels": args.target_pixels,
            }
            if args.target_pixels is not None
            else None,
            "native_target_dimensions": dict(
                Counter(
                    f"{row['native_target_size'][0]}x{row['native_target_size'][1]}"
                    for row in manifest
                    if "native_target_size" in row
                )
            ),
            "caption_prefix": args.caption_prefix,
            "contact_sheet_images": len(previews),
            "evaluation_prompt_count": len(prompts),
            "evaluation_prompt_source": str(Path(args.eval_prompts_jsonl).resolve())
            if args.eval_prompts_jsonl
            else "heldout_captions_only",
            "evaluation_prompts_have_output_dimensions": all("width" in row and "height" in row for row in prompts),
            "limitations": [
                "Only candidates needed to fill the split are decoded; remaining sources are indexed but not image-validated.",
                "Byte/pixel hashes prevent exact-copy leakage among selected images; resized/near-duplicate content is not exhaustively detected.",
                "Default prompts contain held-out captions only; independent compositions must be supplied before visual evaluation. Native output dimensions require --target-pixels or explicit prompts.",
                "Source image resolution is preserved and is not a claim about the training/inference output pixel budget.",
            ],
        }
        write_json(staging / "dataset_report.json", report)
        if output.exists():
            raise ValueError(f"Output directory was created by another process: {output}")
        staging.rename(output)
        return report
    except BaseException:
        shutil.rmtree(staging)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-meta", required=True, action="append", help="Repeat to combine metadata files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--validation-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--repeat-time", type=int, default=1)
    parser.add_argument("--caption-prefix", default="")
    parser.add_argument("--copy-images", action="store_true", help="Copy reusable originals instead of symlinking")
    parser.add_argument("--eval-prompts-jsonl")
    parser.add_argument("--contact-sheet-count", type=int, default=64)
    parser.add_argument(
        "--target-pixels", type=int, help="Annotate native smart_resize sizes without resampling stored images"
    )
    parser.add_argument("--min-pixel-ratio", type=float, default=0.97)
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(build_dataset(parse_args()), indent=2, ensure_ascii=False))
