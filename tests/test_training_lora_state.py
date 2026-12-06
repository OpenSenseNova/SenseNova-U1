"""CPU regressions for training code, without importing its optional CUDA stack."""

import ast
import math
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F


def _training_definitions(relative_path, names, **namespace):
    """Execute the actual definitions with distributed infrastructure supplied by the test."""
    path = Path(__file__).resolve().parents[1] / "training" / relative_path
    source = ast.parse(path.read_text())
    tree = ast.parse("from __future__ import annotations")
    tree.body.extend(node for node in source.body if getattr(node, "name", None) in names)
    module = ModuleType("_training_test_module")
    module.__dict__.update(namespace)
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


_lora = _training_definitions(
    "sensenovavl/model/lora.py",
    {
        "_base_full_features",
        "LoRALinear",
        "require_lora_base_weights",
        "lora_state_dict",
        "load_lora_state_dict",
    },
    torch=torch,
    nn=nn,
    math=math,
    contextmanager=contextmanager,
    ParallelLinearWithCommExt=type("ParallelLinear", (nn.Linear,), {}),
)


class TrainingLoRACheckpointTest(unittest.TestCase):
    @staticmethod
    def _model():
        model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
        model[0] = _lora.LoRALinear(model[0], r=1, alpha=1)
        return model

    def _restore(self, model, state, *, lora_enabled=True, adapter_only=False):
        loader = mock.Mock(side_effect=lambda folder, model: model.load_state_dict(state, strict=False))
        adapter_loader = mock.Mock(return_value={"lora_state_dict": state})
        manager = _training_definitions(
            "sensenovalm/checkpoint/checkpoint_manager.py",
            {"try_load_internevo_ckpt", "CheckpointLoadContent", "CheckpointLoadMask"},
            os=os,
            torch=torch,
            gpc=SimpleNamespace(config={"lora": {"enabled": lora_enabled}}, is_rank_for_log=lambda: False),
            get_fns=lambda folder: ["lora_state.pt"] if adapter_only else [],
            load_model_checkpoint=loader,
            llm_load=adapter_loader,
        )
        manager.process_load_info = lambda info: ("", info["path"], manager.CheckpointLoadMask(("model",)))
        with mock.patch.dict(sys.modules, {"sensenovavl.model.lora": _lora}):
            manager.try_load_internevo_ckpt(SimpleNamespace(model=model), {"path": "/checkpoint"})
        return loader, adapter_loader

    def test_native_checkpoint_restores_weight_and_bias_after_injection(self):
        source = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.fill_(9)
        target = self._model()
        adapter_before = {key: value.clone() for key, value in _lora.lora_state_dict(target).items()}
        native_state = source.state_dict()

        loader, adapter_loader = self._restore(target, native_state)

        torch.testing.assert_close(target[0].base.weight, source[0].weight)
        torch.testing.assert_close(target[0].base.bias, source[0].bias)
        torch.testing.assert_close(target[1].weight, source[1].weight)
        torch.testing.assert_close(target(torch.ones(1, 3)), source(torch.ones(1, 3)))
        for key, expected in adapter_before.items():
            torch.testing.assert_close(target.state_dict()[key], expected)
        self.assertIn("0.weight", native_state)
        self.assertNotIn("0.base.weight", native_state)
        loader.assert_called_once()
        adapter_loader.assert_not_called()

    def test_full_wrapped_checkpoint_restores_base_and_adapters(self):
        source, target = self._model(), self._model()
        with torch.no_grad():
            source[0].lora_B.weight.fill_(2)

        self._restore(target, source.state_dict())

        for key, expected in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[key], expected)

    def test_missing_frozen_base_weight_fails_even_with_non_strict_loading(self):
        target = self._model()
        state = target.state_dict()
        del state["0.base.weight"]

        with self.assertRaisesRegex(RuntimeError, "Full checkpoint is missing LoRA base weights.*0.base.weight"):
            self._restore(target, state)

        self.assertFalse(target[0].base._load_state_dict_pre_hooks)
        # A failed full load must not leave validation hooks on adapter loads.
        _lora.load_lora_state_dict(target, _lora.lora_state_dict(target))

    def test_adapter_only_checkpoint_preserves_base_weights(self):
        source, target = self._model(), self._model()
        with torch.no_grad():
            source[0].lora_A.weight.fill_(3)
            source[0].lora_B.weight.fill_(4)
        base_before = target[0].base.weight.detach().clone()

        loader, adapter_loader = self._restore(target, _lora.lora_state_dict(source), adapter_only=True)

        torch.testing.assert_close(target[0].base.weight, base_before)
        torch.testing.assert_close(target[0].lora_A.weight, source[0].lora_A.weight)
        torch.testing.assert_close(target[0].lora_B.weight, source[0].lora_B.weight)
        loader.assert_not_called()
        adapter_loader.assert_called_once()

    def test_regular_checkpoint_without_lora_is_unchanged(self):
        source, target = nn.Linear(3, 2), nn.Linear(3, 2)

        self._restore(target, source.state_dict(), lora_enabled=False)

        torch.testing.assert_close(target.weight, source.weight)
        torch.testing.assert_close(target.bias, source.bias)

    def test_conflicting_native_and_wrapped_weights_are_rejected(self):
        target = self._model()
        state = target.state_dict()
        state["0.weight"] = state["0.base.weight"] + 1

        with self.assertRaisesRegex(RuntimeError, "Ambiguous LoRA base weights"):
            self._restore(target, state)

    def test_adapter_only_restore_still_rejects_missing_adapter(self):
        target = self._model()
        state = _lora.lora_state_dict(target)
        del state["0.lora_A.weight"]

        with self.assertRaisesRegex(RuntimeError, "load_lora_state_dict mismatch"):
            self._restore(target, state, adapter_only=True)


class EmbeddingLoRAFreezeTest(unittest.TestCase):
    def test_gradient_hook_follows_parameter_state_even_when_config_disagrees(self):
        gpc = SimpleNamespace(
            config=SimpleNamespace(data=SimpleNamespace(micro_num=1)),
            weight_parallel_size=1,
            get_local_rank=lambda mode: 0,
            get_group=lambda mode: None,
        )
        parallel_mode = SimpleNamespace(TENSOR="tensor")
        embedding_module = _training_definitions(
            "sensenovalm/model/modules/embedding.py",
            {"Embedding1D"},
            torch=torch,
            nn=nn,
            F=F,
            gpc=gpc,
            ParallelMode=parallel_mode,
            is_using_isp=lambda: True,
        )
        comm_utils = _training_definitions(
            "sensenovalm/core/parallel/comm/utils.py", {"apply_to_tensors_only"}, torch=torch
        )
        comm_module = _training_definitions(
            "sensenovalm/core/parallel/comm/isp.py",
            {"EmbeddingWeightParallelCommunicator"},
            torch=torch,
            dist=torch.distributed,
            gpc=gpc,
            Embedding1D=embedding_module.Embedding1D,
            apply_to_tensors_only=comm_utils.apply_to_tensors_only,
            _gather=lambda weight, mode, dim: weight.detach().clone(),
            reduce_scatter_raw=lambda grad, group, op, reduce_dim: (grad.clone(), None),
        )

        for requires_grad, configured_freeze in ((False, False), (True, True), (True, False), (False, True)):
            with self.subTest(requires_grad=requires_grad, configured_freeze=configured_freeze):
                embedding = embedding_module.Embedding1D(4, 3)
                embedding.weight.data.fill_(1)
                embedding.weight.requires_grad_(requires_grad)
                original_weight = embedding.weight.detach().clone()
                communicator = comm_module.EmbeddingWeightParallelCommunicator("weight", freeze=configured_freeze)
                communicator.grad_reduce_hook = mock.Mock(wraps=communicator.grad_reduce_hook)

                communicator.register_module_hook(embedding)
                output = embedding(torch.tensor([0, 2]))

                torch.testing.assert_close(output, torch.ones(2, 3))
                torch.testing.assert_close(embedding.weight, original_weight)
                self.assertEqual(output.requires_grad, requires_grad)
                if requires_grad:
                    output.sum().backward()
                    communicator.grad_reduce_hook.assert_called_once_with(embedding.weight)
                    torch.testing.assert_close(
                        embedding.weight.grad, torch.tensor([[1.0] * 3, [0.0] * 3, [1.0] * 3, [0.0] * 3])
                    )
                else:
                    communicator.grad_reduce_hook.assert_not_called()


if __name__ == "__main__":
    unittest.main()
