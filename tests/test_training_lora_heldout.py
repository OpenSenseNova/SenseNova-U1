import ast
import importlib.util
import json
import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "training/sensenovavl/train/lora_validation.py"
spec = importlib.util.spec_from_file_location("lora_validation", MODULE_PATH)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def training_method(relative_path, class_name, method_name, **namespace):
    """Exercise the actual method without importing the optional CUDA stack."""
    path = Path(__file__).resolve().parents[1] / "training" / relative_path
    cls = next(node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) == class_name)
    method = next(node for node in cls.body if getattr(node, "name", None) == method_name)
    module = ast.parse("from __future__ import annotations")
    module.body.append(method)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[method_name]


class HeldoutValidationTests(unittest.TestCase):
    def test_plateau_requires_minimum_steps_and_patience(self):
        tracker = validation.PlateauTracker(min_steps=200, patience=5, relative_min_delta=0.01)
        tracker.update(0, 1.0)
        for step in (20, 40, 60, 80, 100):
            self.assertFalse(tracker.update(step, 1.0)["validation_plateau"])
        self.assertTrue(tracker.update(200, 1.0)["validation_plateau"])
        self.assertEqual(tracker.best_step, 0)

    def test_cumulative_small_improvement_resets_patience(self):
        tracker = validation.PlateauTracker(min_steps=200, patience=5, relative_min_delta=0.01)
        tracker.update(0, 1.0)
        self.assertFalse(tracker.update(50, 0.996)["meaningful_improvement"])
        self.assertFalse(tracker.update(100, 0.992)["meaningful_improvement"])
        result = tracker.update(150, 0.988)
        self.assertTrue(result["meaningful_improvement"])
        self.assertEqual(result["bad_evaluations"], 0)
        self.assertEqual(result["best_step"], 150)

    def test_invalid_losses_and_nonincreasing_steps_fail(self):
        tracker = validation.PlateauTracker()
        tracker.update(0, 1.0)
        for step, loss in ((0, 1.0), (1, float("nan")), (2, float("inf")), (3, -1)):
            with self.subTest(step=step, loss=loss), self.assertRaises(ValueError):
                tracker.update(step, loss)

    def test_rng_is_repeatable_and_training_streams_are_restored_even_on_error(self):
        random.seed(88)
        np.random.seed(88)
        torch.manual_seed(88)
        states = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        samples = []
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with validation.fixed_validation_rng(123):
                    samples.append((random.random(), np.random.random(), torch.rand(4)))
                    raise RuntimeError("intentional")
        self.assertEqual(samples[0][:2], samples[1][:2])
        torch.testing.assert_close(samples[0][2], samples[1][2])
        self.assertEqual(random.getstate(), states[0])
        self.assertTrue(np.array_equal(np.random.get_state()[1], states[1][1]))
        torch.testing.assert_close(torch.get_rng_state(), states[2], rtol=0, atol=0)

    def test_validation_metadata_rejects_training_repeats_and_wrong_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            annotations = root / "validation.jsonl"
            annotations.write_text('{"image":"a.jpg"}\n{"image":"b.jpg"}\n')
            info = {"task": "t2i", "repeat_time": 1, "length": 2, "annotation": str(annotations)}
            meta = root / "meta.json"
            meta.write_text(json.dumps({"heldout": info}))
            result = validation.inspect_validation_meta(meta)
            self.assertEqual(result["images"], 2)
            self.assertEqual(len(result["annotation_sha256"]), 64)
            for update in ({"repeat_time": 40}, {"length": 9}, {"task": "editing"}):
                meta.write_text(json.dumps({"heldout": {**info, **update}}))
                with self.assertRaises(ValueError):
                    validation.inspect_validation_meta(meta)

    def test_rng_context_touches_only_the_assigned_cuda_device(self):
        state = torch.get_rng_state().clone()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=3),
            patch("torch.cuda.get_rng_state", return_value=state) as read_state,
            patch("torch.cuda.set_rng_state") as restore_state,
            patch("torch.cuda.manual_seed"),
            patch("torch.cuda.get_rng_state_all", side_effect=AssertionError("all devices touched")),
            patch("torch.cuda.manual_seed_all", side_effect=AssertionError("all devices touched")),
        ):
            with validation.fixed_validation_rng(123):
                torch.rand(2)
        read_state.assert_called_once_with(3)
        restore_state.assert_called_once_with(state, 3)

    def test_forced_checkpoint_still_honors_stop_signal_on_the_same_step(self):
        save_types = types.SimpleNamespace(NORMAL_CHECKPOINT="normal", SNAPSHOT_CHECKPOINT="snapshot")
        location = "sensenovalm/checkpoint/checkpoint_manager.py"
        should_save = training_method(
            location, "CheckpointManager", "is_now_to_save_ckpt", CheckpointSaveType=save_types
        )
        handle_signal = training_method(
            location,
            "CheckpointManager",
            "quit_signal_handler",
            CheckpointSaveType=save_types,
            torch=torch,
            get_current_device=lambda: "cpu",
            gpc=types.SimpleNamespace(get_global_rank=lambda: 0),
        )
        with tempfile.TemporaryDirectory() as folder, patch("torch.distributed.broadcast"):
            stop_path = Path(folder) / "quit.txt"
            manager = types.SimpleNamespace(stop_file_path=str(stop_path), oss_snapshot_freq=100, checkpoint_every=1000)
            manager.quit_signal_handler = types.MethodType(handle_signal, manager)
            state = types.SimpleNamespace(step_count=100, total_steps=4000)
            for instruction, expected_stop in ((100, True), (-100, False), (0, False)):
                with self.subTest(instruction=instruction):
                    stop_path.write_text(str(instruction))
                    self.assertEqual(should_save(manager, state, force=True), (True, "normal", expected_stop))
            # Preserve ordinary snapshot selection when force is not requested.
            self.assertEqual(should_save(manager, state, force=False), (True, "snapshot", False))

    def test_resumed_initial_evaluation_materializes_checkpoint_before_stopping(self):
        initial_evaluation = training_method(
            "sensenovalm/core/trainer_builder.py", "TrainerBuilder", "_evaluate_initial_lora"
        )
        for step, signal_stop, expected_save in ((0, False, False), (2000, False, True), (2000, True, True)):
            with self.subTest(step=step, signal_stop=signal_stop):
                events = []

                def evaluate(trainer, evaluation_step):
                    self.assertEqual(evaluation_step, step)
                    events.append("evaluate")
                    return {"validation_plateau": False}

                def save(state, dataset_state, *, force):
                    self.assertTrue(force)
                    self.assertEqual(state.step_count, step)
                    self.assertEqual(state.batch_count, step - 1)
                    events.append("save")
                    return signal_stop

                trainer = types.SimpleNamespace(
                    train_state=types.SimpleNamespace(step_count=step, batch_count=step),
                    sensenovavl_dl_custom_infos={},
                    lora_evaluator=types.SimpleNamespace(due=lambda step: True, evaluate=evaluate),
                    ckpt_manager=types.SimpleNamespace(try_save_checkpoint=save),
                )
                self.assertEqual(initial_evaluation(trainer), signal_stop)
                self.assertEqual(trainer.train_state.batch_count, step)
                self.assertEqual(getattr(trainer, "_external_stop_requested", False), signal_stop)
                self.assertEqual(events, ["evaluate", "save"] if expected_save else ["evaluate"])
        trainer.lora_evaluator = types.SimpleNamespace(due=lambda step: False, evaluate=Mock())
        self.assertFalse(initial_evaluation(trainer))
        trainer.lora_evaluator.evaluate.assert_not_called()

    def test_final_budget_not_on_evaluation_interval_is_evaluated_and_saved_before_report(self):
        finish_training = training_method("sensenovalm/core/trainer_builder.py", "TrainerBuilder", "_finish_training")
        for last_evaluation, expected in ((2000, ["evaluate", "save", "wait", "report"]), (2013, ["wait", "report"])):
            with self.subTest(last_evaluation=last_evaluation):
                events = []
                trainer = types.SimpleNamespace(
                    train_state=types.SimpleNamespace(step_count=2013, batch_count=2012),
                    sensenovavl_dl_custom_infos={},
                    lora_evaluator=types.SimpleNamespace(
                        tracker=types.SimpleNamespace(last_step=last_evaluation),
                        evaluate=lambda *args: events.append("evaluate"),
                        finish=lambda *args, **kwargs: events.append("report"),
                    ),
                    ckpt_manager=types.SimpleNamespace(
                        try_save_checkpoint=lambda *args, **kwargs: events.append("save"),
                        wait_async_upload_finish=lambda: events.append("wait"),
                    ),
                )
                finish_training(trainer)
                self.assertEqual(events, expected)
                self.assertEqual(trainer.train_state.batch_count, 2012)

    def test_final_checkpoint_stop_signal_propagates_to_report(self):
        finish_training = training_method("sensenovalm/core/trainer_builder.py", "TrainerBuilder", "_finish_training")
        report = Mock()
        trainer = types.SimpleNamespace(
            train_state=types.SimpleNamespace(step_count=2000, total_steps=2000, batch_count=1999),
            sensenovavl_dl_custom_infos={},
            lora_evaluator=types.SimpleNamespace(
                tracker=types.SimpleNamespace(last_step=1950), evaluate=Mock(), finish=report
            ),
            ckpt_manager=types.SimpleNamespace(
                try_save_checkpoint=Mock(return_value=True), wait_async_upload_finish=Mock()
            ),
        )
        finish_training(trainer)
        self.assertTrue(trainer._external_stop_requested)
        report.assert_called_once_with(trainer, external_stop=True)
        # A stop already detected by the normal batch save must survive even if
        # the final step was just evaluated and needs no additional checkpoint.
        trainer.lora_evaluator.tracker.last_step = 2000
        report.reset_mock()
        trainer.ckpt_manager.try_save_checkpoint.reset_mock()
        finish_training(trainer)
        trainer.ckpt_manager.try_save_checkpoint.assert_not_called()
        report.assert_called_once_with(trainer, external_stop=True)

    def test_external_stop_at_exact_budget_takes_precedence_over_budget_and_plateau(self):
        context = types.ModuleType("sensenovalm.core.context")
        context.global_context = types.SimpleNamespace(get_global_rank=lambda: 0)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"LORA_EVAL_OUTPUT_DIR": folder}),
            patch.dict(sys.modules, {"sensenovalm.core.context": context}),
        ):
            evaluator = validation.HeldoutLoRAEvaluator({"batches": [], "provenance": {"seed": 2026}}, 0)
            evaluator.history.append(evaluator.tracker.update(0, 1.0))
            trainer = types.SimpleNamespace(train_state=types.SimpleNamespace(step_count=2000, total_steps=2000))
            for plateau in (False, True):
                evaluator.history[-1]["validation_plateau"] = plateau
                evaluator.finish(trainer, external_stop=True)
                report = json.loads((Path(folder) / "stopping_report.json").read_text())
                self.assertEqual(report["status"], "external_stop")
                self.assertTrue(report["external_stop_requested"])
                self.assertEqual(report["stopped_step"], 2000)
                evaluator.finish(trainer)
                report = json.loads((Path(folder) / "stopping_report.json").read_text())
                self.assertEqual(report["status"], "validation_plateau" if plateau else "step_budget_exhausted")
                self.assertFalse(report["external_stop_requested"])

    def test_validation_history_extends_total_budget_without_resetting_patience(self):
        with tempfile.TemporaryDirectory() as folder:
            cached = {"batches": [], "provenance": {"seed": 2026, "data_parallel_size": 8}}
            records = [
                {
                    "step": step,
                    "heldout_flow_matching_loss": loss,
                    "provenance": cached["provenance"],
                    "noise_repeats": 2,
                    "checkpoint": f"/run/RUN/training/{step}" if step else None,
                }
                for step, loss in ((0, 1.0), (1850, 0.5), (1900, 0.5), (1950, 0.5), (2000, 0.5), (2050, 0.8))
            ]
            (Path(folder) / "history.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
            with patch.dict(os.environ, {"LORA_EVAL_OUTPUT_DIR": folder, "total_steps": "4000"}):
                evaluator = validation.HeldoutLoRAEvaluator(cached, resume_step=2000)
            self.assertEqual(evaluator.tracker.best_step, 1850)
            self.assertEqual(evaluator.tracker.bad_evaluations, 3)
            self.assertEqual(evaluator.tracker.last_step, 2000)
            self.assertEqual(len(evaluator.history), 5)  # Discard an unsaved future evaluation.
            self.assertFalse(evaluator.due(2000))
            self.assertTrue(evaluator.due(2050))
            self.assertFalse(evaluator.tracker.update(2050, 0.5)["validation_plateau"])
            self.assertTrue(evaluator.tracker.update(2100, 0.5)["validation_plateau"])

    def test_train_state_resume_retains_new_budget_and_runs_exact_remaining_batches(self):
        restore_state = training_method("sensenovalm/core/trainer.py", "TrainState", "load_state_dict")
        for completed, extended in ((2, 4), (2000, 4000)):
            with self.subTest(completed=completed, extended=extended):
                state = types.SimpleNamespace(total_steps=extended)
                restore_state(
                    state,
                    {
                        "batch_count": completed - 1,
                        "step_count": completed,
                        "num_consumed_samples_in_epoch": completed * 8,
                        "num_consumed_tokens": completed * 8192,
                        "inf_nan_skip_batches": 0,
                    },
                )
                self.assertEqual(state.total_steps, extended)
                self.assertEqual(state.batch_count, completed)
                for _ in range(state.batch_count, state.total_steps):
                    state.step_count += 1
                self.assertEqual(state.step_count, extended)

    def test_evaluation_preserves_metrics_modes_rng_and_writes_replayable_report(self):
        with tempfile.TemporaryDirectory() as folder:
            context = types.ModuleType("sensenovalm.core.context")
            context.ParallelMode = types.SimpleNamespace(DATA="data")
            context.global_context = types.SimpleNamespace(get_local_rank=lambda mode: 0, get_global_rank=lambda: 0)
            model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
            model[0].eval()
            model._first_eval_run = False
            metric_hook = type("SchedulerMetricHook", (), {})()
            communication_hook = object()
            trainer = types.SimpleNamespace(
                model=model,
                _engine=types.SimpleNamespace(training=True),
                _schedule=types.SimpleNamespace(_hooks=[metric_hook, communication_hook]),
                optimizer=types.SimpleNamespace(skip_grad_reduce=True, submit_bcast_async=lambda **kwargs: None),
                train_state=types.SimpleNamespace(step_count=50),
                ckpt_manager=types.SimpleNamespace(save_ckpt_folder="local:" + folder + "/checkpoints"),
            )
            batch = {"test": torch.tensor([1.0])}

            def evaluate_mode():
                model.eval()
                model._first_eval_run = True
                trainer._engine.training = False

            def schedule(data, **kwargs):
                self.assertTrue(kwargs["forward_only"])
                self.assertFalse(torch.is_grad_enabled())
                self.assertNotIn(metric_hook, trainer._schedule._hooks)
                self.assertIn(communication_hook, trainer._schedule._hooks)
                data["test"].add_(1)
                return None, None, torch.tensor(0.0), {"image_gen_loss_t2i": torch.rand(())}

            trainer.eval = evaluate_mode
            trainer.execute_schedule = schedule
            cached = {"batches": [batch], "provenance": {"seed": 2026}}
            env = {"LORA_EVAL_OUTPUT_DIR": folder, "LORA_EVAL_NOISE_REPEATS": "2"}
            with (
                patch.dict(os.environ, env),
                patch.dict(sys.modules, {"sensenovalm.core.context": context}),
                patch("torch.cuda.current_device", return_value="cpu"),
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.distributed.all_reduce"),
            ):
                evaluator = validation.HeldoutLoRAEvaluator(cached, 0)
                baseline = evaluator.evaluate(trainer, 0)
                subsequent = evaluator.evaluate(trainer, 50)
                self.assertEqual(baseline["heldout_flow_matching_loss"], subsequent["heldout_flow_matching_loss"])
                self.assertEqual(float(batch["test"]), 1.0)
                self.assertTrue(model.training)
                self.assertFalse(model[0].training)
                self.assertTrue(model[1].training)
                self.assertTrue(trainer._engine.training)
                self.assertFalse(model._first_eval_run)
                self.assertTrue(trainer.optimizer.skip_grad_reduce)
                self.assertEqual(trainer._schedule._hooks, [metric_hook, communication_hook])
                evaluator.finish(trainer)
                report = json.loads((Path(folder) / "stopping_report.json").read_text())
                self.assertEqual(report["status"], "step_budget_exhausted")
                self.assertTrue(report["best_is_untrained_base"])
                self.assertIsNone(report["best_checkpoint"])
                restored = validation.HeldoutLoRAEvaluator(cached, 50)
                self.assertEqual(restored.tracker.best_step, 0)
                self.assertEqual(restored.tracker.last_step, 50)
                self.assertFalse(restored.due(50))
                with self.assertRaisesRegex(ValueError, "changed on resume"):
                    validation.HeldoutLoRAEvaluator({**cached, "provenance": {"seed": 100}}, 50)


if __name__ == "__main__":
    unittest.main()
