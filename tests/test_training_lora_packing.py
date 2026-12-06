"""Exercise the real packing iterator without loading the optional CUDA stack."""

import ast
import bisect
import io
import pickle
import types
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from torch.utils.data import IterableDataset

SOURCE = Path(__file__).resolve().parents[1] / "training/sensenovavl/data/dataset_interleaved_iterable.py"


class FakeSource:
    dataset_type = "pair"
    ds_name = "heldout_pack_fixture"
    length = 2
    max_num_images = 8
    max_tokens = 8192

    def __iter__(self):
        return iter(())


def make_packer(config, **kwargs):
    node = next(node for node in ast.parse(SOURCE.read_text()).body if getattr(node, "name", None) == "PackedDataset")
    module = ast.parse("from __future__ import annotations")
    module.body.append(node)
    namespace = {
        "IterableDataset": IterableDataset,
        "ImageTextPairDataset": type("UnusedImageTextPairDataset", (), {}),
        "InterleavedDataset": type("UnusedInterleavedDataset", (), {}),
        "gpc": types.SimpleNamespace(config=types.SimpleNamespace(data=config)),
        "get_rank": lambda: 0,
        "get_world_size": lambda: 1,
        "get_worker_info": lambda: None,
        "logger": Mock(),
        "torch": torch,
        "np": np,
        "bisect": bisect,
        "io": io,
        "pickle": pickle,
        "IGNORE_TOKEN_ID": -100,
        "IMG_START_TOKEN": "start",
        "IMG_CONTEXT_TOKEN": "image",
        "IMG_END_TOKEN": "end",
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    tokenizer = types.SimpleNamespace(unk_token_id=0, convert_tokens_to_ids={"start": 2, "image": 1, "end": 3}.get)
    return namespace["PackedDataset"](
        tokenizer, 0, 1, [FakeSource()], max_packed_tokens=8192, allow_overflow=False, **kwargs
    )


def nonsquare_sample(width, height):
    image_tokens = width * height // (32 * 32)
    input_ids = torch.tensor([42] * 16 + [2] + [1] * image_tokens + [3] + [42] * 14)
    return {
        "input_ids": input_ids,
        "labels": input_ids.clone(),
        # Real image shapes, with no pixel allocation: packing uses image count
        # and prompt tokens, while image decoding/model execution is out of scope.
        "pixel_values": [torch.empty((3, height, width), device="meta")],
        "image_seq_lens": [image_tokens],
        "image_flags": torch.tensor([1]),
        "image_for_gen_flags": torch.tensor([True]),
    }


class NativeImagePackingTests(unittest.TestCase):
    def test_image_cap_yields_two_batches_even_when_both_prompts_fit(self):
        packer = make_packer({"dynamic_image_version": "native_resolution", "native_image_count_limit": 1})
        samples = [nonsquare_sample(1536, 2688), nonsquare_sample(1920, 2144)]
        self.assertLess(sum(sample["input_ids"].numel() for sample in samples), 8192)
        source = iter(samples)
        packer.next_data = lambda index: next(source)
        iterator = iter(packer)
        batches = [next(iterator), next(iterator)]
        self.assertEqual([len(batch["pixel_values"]) for batch in batches], [1, 1])
        self.assertEqual([batch["image_seq_lens"] for batch in batches], [[4032], [4020]])
        self.assertEqual([batch["input_ids"].numel() for batch in batches], [4064, 4052])
        self.assertEqual(packer.datasets[0].max_num_images, 1)

    def test_default_native_packing_still_merges_the_same_two_images(self):
        packer = make_packer({"dynamic_image_version": "native_resolution"})
        source = iter([nonsquare_sample(1536, 2688), nonsquare_sample(1920, 2144)])
        packer.next_data = lambda index: next(source)
        batch = next(iter(packer))
        self.assertEqual(len(batch["pixel_values"]), 2)
        self.assertEqual(batch["image_seq_lens"], [4032, 4020])
        self.assertEqual(batch["input_ids"].numel(), 8116)
        self.assertEqual(packer.num_images_expected, 32768)

    def test_native_limit_rejects_nonpositive_and_noninteger_values(self):
        for value in (0, -1, True, False, 1.5, "1", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                make_packer({"dynamic_image_version": "native_resolution", "native_image_count_limit": value})

    def test_non_native_mode_keeps_its_existing_image_count(self):
        packer = make_packer({"dynamic_image_version": "v3", "native_image_count_limit": 1}, num_images_expected=3)
        self.assertEqual(packer.num_images_expected, 3)
        self.assertEqual(packer.datasets[0].max_num_images, 3)


if __name__ == "__main__":
    unittest.main()
