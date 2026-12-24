import importlib.util
import json
import os
import sys
import tempfile
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import torch
from PIL import Image

from sensenova_u1.prompt_enhance import (
    DEFAULT_PE_MAX_NEW_TOKENS,
    DEFAULT_PE_MODEL,
    DEFAULT_PE_SEED,
    DEFAULT_PE_TEMPERATURE,
    DEFAULT_PE_TOP_K,
    DEFAULT_PE_TOP_P,
    enhance_prompts,
)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t2i_example", ROOT / "examples/t2i/inference.py")
t2i = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t2i)


class LocalPromptEnhancementTest(unittest.TestCase):
    def test_qwen35_generation_is_available(self):
        from transformers import AutoConfig, AutoModelForImageTextToText

        with torch.device("meta"):
            config = AutoConfig.for_model("qwen3_5")
            model = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")
        self.assertTrue(model.can_generate())

    def test_old_transformers_fails_before_downloading_weights(self):
        with patch("transformers.__version__", "5.1.0"), patch("huggingface_hub.snapshot_download") as download:
            with self.assertRaisesRegex(RuntimeError, "transformers>=5.2.0"):
                enhance_prompts(["a blue sky"])
            download.assert_not_called()

    def test_one_load_for_multiple_prompts_and_release_on_success_or_failure(self):
        for ending, decoded in ((7, "expanded"), (99, "partial"), (7, ""), (7, " \n")):
            with self.subTest(ending=ending, decoded=decoded), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "system_prompt.txt").write_text("Expand the prompt.")
                tokenizer = Mock()
                tokenizer.convert_tokens_to_ids.return_value = [7, 8]
                tokenizer.apply_chat_template.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
                tokenizer.decode.return_value = decoded
                refs = []
                generation_kwargs = []

                class Model:
                    def eval(self):
                        return self

                    def generate(self, **kwargs):
                        generation_kwargs.append(kwargs)
                        return torch.tensor([[1, 2, 3, ending]])

                def load_model(*args, **kwargs):
                    model = Model()
                    refs.append(weakref.ref(model))
                    return model

                with (
                    patch("huggingface_hub.snapshot_download", return_value=directory) as download,
                    patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
                    patch("transformers.AutoModelForImageTextToText.from_pretrained", side_effect=load_model) as load,
                    patch("torch.manual_seed") as manual_seed,
                    patch("torch.cuda.device", return_value=nullcontext()) as cuda_device,
                    patch("torch.cuda.empty_cache") as empty_cache,
                ):
                    if ending == 99:
                        with self.assertRaisesRegex(RuntimeError, "Incomplete prompt"):
                            enhance_prompts(["first"], device="cuda:1")
                    elif not decoded.strip():
                        with self.assertRaises(RuntimeError):
                            enhance_prompts(["first"], device="cuda:1")
                    else:
                        self.assertEqual(enhance_prompts(["first", "second"], device="cuda:1"), ["expanded"] * 2)
                        self.assertEqual(tokenizer.apply_chat_template.call_count, 2)
                        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
                    for kwargs in generation_kwargs:
                        self.assertTrue(kwargs["do_sample"])
                        self.assertEqual(kwargs["temperature"], DEFAULT_PE_TEMPERATURE)
                        self.assertEqual(kwargs["top_k"], DEFAULT_PE_TOP_K)
                        self.assertEqual(kwargs["top_p"], DEFAULT_PE_TOP_P)
                        self.assertEqual(kwargs["max_new_tokens"], DEFAULT_PE_MAX_NEW_TOKENS)
                    self.assertEqual(manual_seed.call_count, len(generation_kwargs))
                    manual_seed.assert_called_with(DEFAULT_PE_SEED)
                    download.assert_called_once_with(DEFAULT_PE_MODEL)
                    load.assert_called_once()
                    self.assertEqual(load.call_args.kwargs["device_map"], {"": "cuda:1"})
                    self.assertIsNone(refs[0]())
                    cuda_device.assert_called_once_with(torch.device("cuda:1"))
                    empty_cache.assert_called_once()

    def test_empty_or_invalid_input_does_not_download_weights(self):
        with patch("huggingface_hub.snapshot_download") as download:
            self.assertEqual(enhance_prompts([]), [])
            with self.assertRaises(ValueError):
                enhance_prompts([" "])
            with self.assertRaises(ValueError):
                enhance_prompts(["prompt"], max_new_tokens=0)
            with self.assertRaises(ValueError):
                enhance_prompts(["prompt"], temperature=0)
            with self.assertRaises(ValueError):
                enhance_prompts(["prompt"], top_k=-1)
            with self.assertRaises(ValueError):
                enhance_prompts(["prompt"], top_p=0)
            with self.assertRaises(ValueError):
                enhance_prompts(["prompt"], top_p=1.1)
            download.assert_not_called()


class T2IPromptEnhancementTest(unittest.TestCase):
    def test_dotenv_cannot_switch_default_local_backend_to_api(self):
        args = SimpleNamespace(enhance=True, device="cpu", print_enhance=False)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(t2i, "__file__", str(Path(directory) / "examples/t2i/inference.py")),
            patch.dict(os.environ, {}, clear=True),
            patch("sensenova_u1.prompt_enhance.enhance_prompts", return_value=["expanded"]) as local,
            patch("sensenova_u1.prompt_enhance.PromptEnhancer.from_env") as remote,
        ):
            (Path(directory) / ".env").write_text("U1_ENHANCE_BACKEND=chat_completions\n")
            self.assertEqual(t2i._enhance_prompts(args, ["original"]), ["expanded"])
            local.assert_called_once_with(["original"], DEFAULT_PE_MODEL, device="cpu")
            remote.assert_not_called()
            args.enhance = None
            self.assertEqual(t2i._enhance_prompts(args, ["original"]), ["original"])
            self.assertEqual(local.call_count, 1)

    def test_explicit_model_overrides_api_backend(self):
        env = {"U1_ENHANCE_BACKEND": "chat_completions", "U1_ENHANCE_API_KEY": "test-key"}
        enhancer = SimpleNamespace(aenhance=AsyncMock(return_value="remote"), aclose=AsyncMock())
        for model in ("./local-model", DEFAULT_PE_MODEL):
            argv = ["t2i", "--model_path", "image-model", "--device", "cpu", "--prompt", "private", "--enhance", model]
            with (
                self.subTest(model=model),
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, env),
                patch("sensenova_u1.prompt_enhance.enhance_prompts", return_value=["expanded"]) as local,
                patch("sensenova_u1.prompt_enhance.PromptEnhancer.from_env", return_value=enhancer) as remote,
            ):
                args = t2i.parse_args()
                self.assertEqual(t2i._enhance_prompts(args, [args.prompt]), ["expanded"])
                local.assert_called_once_with(["private"], model, device="cpu")
                remote.assert_not_called()

    def test_api_uses_dotenv_endpoint_and_shell_key(self):
        endpoint = "https://custom.invalid/v1/chat/completions"
        env = {"U1_ENHANCE_BACKEND": "chat_completions", "U1_ENHANCE_API_KEY": "shell-key"}

        def respond(request):
            self.assertEqual(str(request.url), endpoint)
            self.assertEqual(request.headers["Authorization"], "Bearer shell-key")
            return httpx.Response(200, request=request, json={"choices": [{"message": {"content": "expanded"}}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(t2i, "__file__", str(Path(directory) / "examples/t2i/inference.py")),
            patch.dict(os.environ, env, clear=True),
            patch.object(httpx, "AsyncClient", return_value=client),
        ):
            (Path(directory) / ".env").write_text(f"U1_ENHANCE_ENDPOINT={endpoint}\nU1_ENHANCE_API_KEY=file-key\n")
            args = SimpleNamespace(enhance=True, print_enhance=False)
            self.assertEqual(t2i._enhance_prompts(args, ["original"]), ["expanded"])

    def test_explicit_api_backend_closes_on_failure(self):
        argv = ["t2i", "--model_path", "image-model", "--prompt", "original", "--enhance"]
        enhancer = SimpleNamespace(aenhance=AsyncMock(side_effect=RuntimeError("API failed")), aclose=AsyncMock())
        with (
            patch.object(sys, "argv", argv),
            patch.dict(os.environ, {"U1_ENHANCE_BACKEND": "chat_completions"}),
            patch("sensenova_u1.prompt_enhance.PromptEnhancer.from_env", return_value=enhancer),
        ):
            args = t2i.parse_args()
            with self.assertRaisesRegex(RuntimeError, "API failed"):
                t2i._enhance_prompts(args, ["original"])
            enhancer.aclose.assert_awaited_once()

    def test_single_and_jsonl_enhance_before_image_model_load(self):
        for mode in ("single", "jsonl"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                samples = [{"prompt": "one", "width": 64, "height": 96, "seed": 7, "think": True}, {"prompt": "two"}]
                (path / "input.jsonl").write_text("\n".join(json.dumps(sample) for sample in samples))
                source = ["--prompt", "one"] if mode == "single" else ["--jsonl", str(path / "input.jsonl")]
                argv = [
                    "t2i",
                    "--model_path",
                    "image-model",
                    "--device",
                    "cpu",
                    "--enhance",
                    "--width",
                    "64",
                    "--height",
                    "64",
                    "--output",
                    str(path / "image.png"),
                    "--output_dir",
                    directory,
                    *source,
                ]
                events = []
                engine = Mock(last_think_text="test")
                engine.generate.return_value = [Image.new("RGB", (1, 1))]

                def expand(prompts, model_path, *, device):
                    events.append("enhance")
                    self.assertEqual(model_path, DEFAULT_PE_MODEL)
                    return [p + " expanded" for p in prompts]

                def load(*args, **kwargs):
                    events.append("load-image-model")
                    self.assertEqual(events, ["enhance", "load-image-model"])
                    return engine

                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(os.environ, {}, clear=True),
                    patch("sensenova_u1.prompt_enhance.enhance_prompts", side_effect=expand),
                    patch.object(t2i, "SenseNovaU1T2I", side_effect=load),
                ):
                    t2i.main()
                calls = engine.generate.call_args_list
                self.assertEqual(
                    [call.args[0] for call in calls],
                    ["one expanded"] if mode == "single" else ["one expanded", "two expanded"],
                )
                if mode == "jsonl":
                    self.assertEqual(calls[0].kwargs["image_size"], (64, 96))
                    self.assertEqual(calls[0].kwargs["seed"], 7)
                    self.assertTrue(calls[0].kwargs["think_mode"])


if __name__ == "__main__":
    unittest.main()
