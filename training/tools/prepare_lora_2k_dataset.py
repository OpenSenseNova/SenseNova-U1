#!/usr/bin/env python3
"""Prepare a reproducible square LoRA dataset with a held-out validation split.

Source images are never modified. Transparency is composited on white before
resizing, and non-square images are padded rather than cropped. Upsampling is
recorded explicitly; it does not create native high-resolution training detail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def white_rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        source.load()
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def difference_hash(image: Image.Image) -> int:
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    result = 0
    for row in range(8):
        for column in range(8):
            result = (result << 1) | (pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return result


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def prepare(args: argparse.Namespace) -> dict:
    source_meta = Path(args.input_meta).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if args.size <= 0 or args.validation_count < 1 or args.repeat_time < 1:
        raise ValueError("size, validation_count and repeat_time must be positive")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite nonempty output directory: {output}")
    entries = json.loads(source_meta.read_text(encoding="utf-8"))
    if len(entries) != 1:
        raise ValueError("input_meta must contain exactly one source dataset")
    source_name, meta = next(iter(entries.items()))
    root = Path(meta["root"])
    root = (root if root.is_absolute() else source_meta.parent / root).resolve()
    annotation = Path(meta["annotation"])
    annotation = annotation if annotation.is_absolute() else source_meta.parent / annotation
    if output == root or root.is_relative_to(output):
        raise ValueError("output directory would contain or overwrite source images")
    overrides = json.loads(Path(args.captions_json).read_text(encoding="utf-8")) if args.captions_json else None
    originals = [json.loads(line) for line in annotation.read_text(encoding="utf-8").splitlines() if line.strip()]
    sources, excluded, seen_pixels, seen_ids = [], [], {}, set()
    for original in originals:
        identifier = str(original["id"])
        if identifier in seen_ids:
            raise ValueError(f"Duplicate annotation id: {identifier}")
        seen_ids.add(identifier)
        relative_image = Path(original["image"])
        if relative_image.is_absolute() or ".." in relative_image.parts:
            raise ValueError(f"Expected a relative image path within the dataset: {relative_image}")
        # Existing datasets intentionally symlink images to their raw sources.
        path = (root / relative_image).resolve()
        image = white_rgb(path)
        pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if pixel_hash in seen_pixels:
            excluded.append({"id": identifier, "duplicate_of": seen_pixels[pixel_hash], "source": str(path)})
            continue
        seen_pixels[pixel_hash] = identifier
        human = [item["value"] for item in original["conversations"] if item["from"] == "human"]
        if len(human) != 1 or not human[0].strip():
            raise ValueError(f"Expected exactly one nonempty caption: {identifier}")
        caption = overrides[identifier] if overrides is not None else human[0]
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Invalid caption override: {identifier}")
        with Image.open(path) as raw:
            source_mode = raw.mode
            source_size = list(raw.size)
            transparent = raw.convert("RGBA").getchannel("A").getextrema()[0] < 255
        sources.append({
            "id": identifier, "source": str(path), "source_sha256": sha256(path),
            "source_size": source_size, "oriented_size": list(image.size), "source_mode": source_mode,
            "had_transparency": transparent, "composited_rgb_sha256": pixel_hash,
            "dhash": f"{difference_hash(image):016x}", "original_caption": human[0], "caption": caption,
        })
    if len(sources) <= args.validation_count:
        raise ValueError("Not enough unique images for both training and validation")

    # Similar images form one component, so recompressed/near-identical examples
    # cannot cross the split. dHash is a conservative screen, not semantic proof.
    groups = []
    near_pairs = []
    for source in sorted(sources, key=lambda item: item["id"]):
        matches = []
        for index, group in enumerate(groups):
            for member in group:
                distance = (int(source["dhash"], 16) ^ int(member["dhash"], 16)).bit_count()
                if distance <= args.near_duplicate_distance:
                    near_pairs.append({"first": source["id"], "second": member["id"], "distance": distance})
                    matches.append(index)
                    break
        group = [source]
        for index in reversed(matches):
            group.extend(groups.pop(index))
        groups.append(group)
    groups.sort(key=lambda group: hashlib.sha256(
        f"{args.seed}:".encode() + min(item["composited_rgb_sha256"] for item in group).encode()
    ).hexdigest())
    # Exact requested holdout size where component sizes allow it.
    possible = {0: []}
    for index, group in enumerate(groups):
        for count, chosen in list(possible.items()):
            if count + len(group) <= args.validation_count and count + len(group) not in possible:
                possible[count + len(group)] = chosen + [index]
    if args.validation_count not in possible:
        raise ValueError("Cannot make requested holdout size without splitting near-duplicate groups")
    held_out = {item["id"] for index in possible[args.validation_count] for item in groups[index]}
    if args.validation_ids_json:
        held_out = set(json.loads(Path(args.validation_ids_json).read_text(encoding="utf-8")))
        if len(held_out) != args.validation_count or not held_out.issubset({row["id"] for row in sources}):
            raise ValueError("Explicit validation IDs must select validation_count unique retained images")
        for group in groups:
            selected = held_out.intersection(row["id"] for row in group)
            if selected and len(selected) != len(group):
                raise ValueError("Explicit validation IDs split a near-duplicate group")
    output.mkdir(parents=True, exist_ok=True)
    manifest, splits = [], {"train": [], "val": []}
    contact = Image.new("RGB", (7 * 180, math.ceil(len(sources) / 7) * 204), "#eeeeee")
    draw = ImageDraw.Draw(contact)
    for index, source in enumerate(sorted(sources, key=lambda item: item["id"])):
        split = "val" if source["id"] in held_out else "train"
        image = white_rgb(Path(source["source"]))
        scale = args.size / max(image.size)
        resized_size = tuple(max(1, round(edge * scale)) for edge in image.size)
        offset = tuple((args.size - edge) // 2 for edge in resized_size)
        canvas = Image.new("RGB", (args.size, args.size), "white")
        canvas.paste(image.resize(resized_size, Image.Resampling.LANCZOS), offset)
        filename = f"{index:04d}_{source['source_sha256'][:12]}.png"
        target = output / split / "images" / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(target)
        row = dict(source, split=split, output_image=str(target), output_sha256=sha256(target),
                   output_size=[args.size, args.size], resized_size=list(resized_size), pad_offset=list(offset),
                   scale=scale, upsampled=scale > 1, transform="exif_transpose; alpha_on_white; lanczos; pad_white")
        manifest.append(row)
        splits[split].append({"id": source["id"], "image": filename, "conversations": [
            {"from": "human", "value": source["caption"]}, {"from": "gpt", "value": "<image>"},
        ]})
        image.thumbnail((174, 174), Image.Resampling.LANCZOS)
        x, y = (index % 7) * 180, (index // 7) * 204
        contact.paste(image, (x + (180 - image.width) // 2, y))
        draw.text((x + 3, y + 177), f"{source['id']}\n{split}", fill="blue" if split == "val" else "black")
    for split, records in splits.items():
        annotation_path = output / split / "annotations.jsonl"
        write_jsonl(annotation_path, records)
        write_json(output / f"{split}_meta.json", {f"{source_name}_{split}_{args.size}": {
            "root": str(output / split / "images"), "annotation": str(annotation_path), "length": len(records),
            "repeat_time": args.repeat_time if split == "train" else 1, "task": "t2i",
        }})
    novel = [
        "Sticker of a disney_princess. A young adult woman with short turquoise hair, round glasses and a yellow raincoat, holding a tiny potted cactus and smiling, on a plain white background.",
        "Sticker of a disney_princess. A young adult woman with dark skin and long purple braids, wearing an orange sweater, sipping a cup of tea with a relaxed expression, on a plain white background.",
        "Sticker of a disney_princess. A young adult woman with a silver bob haircut and a blue denim jacket, giving a peace sign with an amused smile, on a plain white background.",
        "Sticker of a disney_princess. A young adult woman with curly auburn hair and a green hoodie, holding a sleepy ginger cat in her arms with a delighted expression, on a plain white background.",
        "Sticker of a disney_princess. A cheerful young adult man with curly black hair and a purple astronaut suit, holding a tiny model rocket and giving a thumbs-up, on a plain white background.",
        "Sticker of a disney_princess. An orange cat wearing a green superhero cape, standing with one paw raised and a proud expression, on a plain white background.",
    ]
    prompts = [{"id": f"heldout_{Path(row['id']).stem}", "category": "heldout_caption", "prompt": row["caption"],
                "reference_image": row["output_image"]} for row in manifest if row["split"] == "val"]
    prompts.extend({"id": f"novel_{index:02d}", "category": "novel_composition", "prompt": prompt}
                   for index, prompt in enumerate(novel))
    prompts.extend([
        {"id": "control_no_trigger_portrait", "category": "no_trigger_control", "prompt": novel[0].removeprefix("Sticker of a disney_princess. ")},
        {"id": "control_no_trigger_landscape", "category": "no_trigger_control", "prompt": "A realistic photograph of a snow-covered mountain reflected in a still alpine lake at dawn, soft natural light, no people and no text."},
    ])
    for index, prompt in enumerate(prompts):
        prompt.update(width=args.size, height=args.size, seed=args.seed + index)
    write_jsonl(output / "eval_prompts.jsonl", prompts)
    write_jsonl(output / "manifest.jsonl", manifest)
    contact.save(output / "source_contact_sheet.jpg", quality=92)
    summary = {
        "input_meta": str(source_meta), "input_meta_sha256": sha256(source_meta),
        "input_annotations_sha256": sha256(annotation), "captions_json": args.captions_json,
        "captions_sha256": sha256(Path(args.captions_json)) if args.captions_json else None,
        "output_dir": str(output), "size": args.size, "seed": args.seed,
        "validation_ids_json": args.validation_ids_json,
        "validation_ids_sha256": sha256(Path(args.validation_ids_json)) if args.validation_ids_json else None,
        "source_count": len(originals), "unique_count": len(sources), "split_counts": {k: len(v) for k, v in splits.items()},
        "source_dimensions": dict(Counter(f"{row['source_size'][0]}x{row['source_size'][1]}" for row in manifest)),
        "transparent_count": sum(row["had_transparency"] for row in manifest),
        "upsampled_count": sum(row["upsampled"] for row in manifest), "excluded_exact_duplicates": excluded,
        "near_duplicate_threshold": args.near_duplicate_distance, "near_duplicate_pairs": near_pairs,
        "evaluation_prompt_count": len(prompts),
        "limitations": ["Lanczos upsampling does not add native image detail.",
                        "dHash screens near-duplicates but is not a semantic identity guarantee.",
                        "Held-out loss and paired images assess this small dataset, not general image quality."],
    }
    write_json(output / "dataset_report.json", summary)
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-meta", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--captions-json")
    parser.add_argument("--validation-ids-json", help="Optional curated IDs, still checked for duplicate leakage")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--validation-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--repeat-time", type=int, default=40)
    parser.add_argument("--near-duplicate-distance", type=int, default=4)
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(prepare(parse_args()), indent=2))
