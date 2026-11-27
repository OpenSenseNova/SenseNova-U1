"""Fixed held-out flow-matching evaluation for single-stage LoRA training.

This measures generalization loss, not image style. A validation plateau must be
paired with rendered, prompt/seed-matched image comparisons before drawing any
conclusion about style transfer.
"""

import copy
import hashlib
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

METRIC_DEFINITION = "image_gen_loss_t2i: global token-weighted mean over all held-out images and noise repeats (v2)"


def validation_patch_count(batch):
    """Count generation patches; the model's fixed merge factor cancels in weights."""
    data = batch[0]
    count = 0
    for grid, flags in zip(data["image_grid_hw"], data["image_for_gen_flags"]):
        if grid is None:
            raise ValueError("Held-out token weighting requires native-resolution image grids")
        count += int(grid[flags.bool()].prod(dim=-1).sum())
    if count < 1:
        raise ValueError("Held-out batch must contain generation patches")
    return count


def validation_batch_weights(rank_patch_counts):
    """Return global mean patch counts per batch and legacy-metric compatibility."""
    counts = np.asarray(rank_patch_counts, dtype=np.float64)
    if counts.ndim != 2 or counts.size == 0 or not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Every validation rank/batch must have a positive finite patch count")
    return counts.mean(axis=0).tolist(), bool((counts == counts.flat[0]).all())


class PlateauTracker:
    """Stop after a configurable number of evaluations without meaningful gain."""

    def __init__(self, min_steps=200, patience=5, relative_min_delta=0.01):
        if min_steps < 0 or patience < 1 or not 0 <= relative_min_delta < 1:
            raise ValueError("Invalid plateau settings")
        self.min_steps = min_steps
        self.patience = patience
        self.relative_min_delta = relative_min_delta
        self.best_loss = None
        self.best_step = None
        self.anchor_loss = None
        self.bad_evaluations = 0
        self.last_step = -1

    def update(self, step, loss):
        if step <= self.last_step or not math.isfinite(loss) or loss < 0:
            raise ValueError("Validation steps must increase and losses must be finite and nonnegative")
        self.last_step = step
        improved = self.best_loss is None or loss < self.best_loss
        if improved:
            self.best_loss, self.best_step = loss, step
        meaningful = self.anchor_loss is None or loss < self.anchor_loss * (1 - self.relative_min_delta)
        if meaningful:
            self.anchor_loss = loss
            self.bad_evaluations = 0
        else:
            self.bad_evaluations += 1
        plateau = step >= self.min_steps and self.bad_evaluations >= self.patience
        return {
            "step": step,
            "heldout_flow_matching_loss": loss,
            "best_step": self.best_step,
            "best_loss": self.best_loss,
            "best_improved": improved,
            "meaningful_improvement": meaningful,
            "bad_evaluations": self.bad_evaluations,
            "validation_plateau": plateau,
        }


@contextmanager
def fixed_validation_rng(seed):
    """Seed evaluation without consuming any training random stream."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    # torchrun exposes every GPU to every process. Touch only the assigned
    # device, otherwise evaluation creates CUDA contexts on all visible GPUs.
    cuda_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    cuda_state = torch.cuda.get_rng_state(cuda_device) if cuda_device is not None else None
    parallel_rng = sys.modules.get("sensenovalm.core.context.random")
    parallel_states = parallel_rng.get_states(copy=True) if parallel_rng is not None else {}
    parallel_mode = parallel_rng.get_current_mode() if parallel_rng is not None else None
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.random.default_generator.manual_seed(seed)
        if cuda_state is not None:
            torch.cuda.manual_seed(seed)
            for index, mode in enumerate(parallel_states):
                torch.cuda.manual_seed(seed + index)
                parallel_rng.set_seed_states(mode, torch.cuda.get_rng_state().clone())
            if parallel_mode is not None:
                parallel_rng.set_mode(parallel_mode, update_rng_current_mode=False)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if parallel_rng is not None:
            for mode, state in parallel_states.items():
                parallel_rng.set_seed_states(mode, state)
            if parallel_mode is not None:
                parallel_rng.set_mode(parallel_mode, update_rng_current_mode=False)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, cuda_device)


def inspect_validation_meta(meta_path):
    """Reject repeated or empty validation sets and fingerprint their annotations."""
    meta_path = Path(meta_path).resolve()
    metadata_bytes = meta_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    digest = hashlib.sha256(metadata_bytes)
    count = 0
    for info in metadata.values():
        if info.get("task") != "t2i" or info.get("repeat_time", 1) != 1:
            raise ValueError("Validation metadata must contain only t2i datasets with repeat_time=1")
        annotation_bytes = Path(info["annotation"]).read_bytes()
        digest.update(annotation_bytes)
        samples = [json.loads(line) for line in annotation_bytes.splitlines() if line.strip()]
        if len(samples) != info["length"]:
            raise ValueError("Validation metadata length differs from annotation length")
        count += len(samples)
    if count < 1:
        raise ValueError("Validation set must not be empty")
    return {"meta_path": str(meta_path), "annotation_sha256": digest.hexdigest(), "images": count}


def build_lora_validation_batches():
    """Cache one pass of held-out CPU batches, using an independent data loader."""
    meta_path = os.environ.get("VAL_DATA_META")
    if not meta_path:
        return None
    import torch.distributed as dist
    from sensenovalm.core.context import ParallelMode
    from sensenovalm.core.context import global_context as gpc

    from sensenovavl.data import build_train_loader_with_data_type

    if gpc.get_world_size(ParallelMode.PIPELINE) != 1:
        raise ValueError("Held-out LoRA evaluation currently requires pipeline size 1")
    provenance = inspect_validation_meta(meta_path)
    dp_size = gpc.get_world_size(ParallelMode.DATA)
    if provenance["images"] % dp_size:
        raise ValueError("Held-out image count must be divisible by the data parallel world size")
    seed = int(os.environ.get("LORA_EVAL_SEED", "20261128"))
    original_data = gpc.config.data
    validation_data = copy.deepcopy(original_data)
    for key, value in {
        "meta_path": str(Path(meta_path).resolve()),
        "micro_num": 1,
        "num_images_expected": 1,
        "num_workers": 0,
        "persistent_workers": False,
        "pin_memory": False,
        "data_augment": False,
        "replacement": False,
        "cfg_txt_uncond_drop_prob": 0.0,
        "cfg_img_uncond_drop_prob": 0.0,
        "cfg_txtimg_uncond_drop_prob": 0.0,
    }.items():
        validation_data[key] = value
    batches = []
    try:
        gpc.config.data = validation_data
        with fixed_validation_rng(seed + gpc.get_local_rank(ParallelMode.DATA)):
            loader, _ = build_train_loader_with_data_type()
            # Native-resolution training overrides this to 32768 in PackedDataset;
            # evaluation needs one image per batch, without waiting for a full pack.
            if hasattr(loader.dataset, "num_images_expected"):
                loader.dataset.num_images_expected = 1
            iterator = iter(loader)
            for _ in range(provenance["images"] // dp_size):
                batch = list(next(iterator))
                for key in ("worker_state_key_list", "worker_state_dict_list", "worker_state_custom_infos_list"):
                    batch[0].pop(key, None)
                if gpc.get_world_size(ParallelMode.COMMON_DATA) > 1:
                    dist.broadcast_object_list(
                        batch,
                        src=gpc.get_ranks_in_group(ParallelMode.COMMON_DATA)[0],
                        group=gpc.get_group(ParallelMode.COMMON_DATA),
                    )
                for key in ("num_samples", "num_padding_tokens", "is_empty_data_list"):
                    batch[0].pop(key, None)
                if sum(int(flags.sum()) for flags in batch[0]["image_for_gen_flags"]) != 1:
                    raise ValueError("Each held-out batch must contain exactly one generation image")
                batches.append(batch)
    finally:
        gpc.config.data = original_data
    patch_counts = [validation_patch_count(batch) for batch in batches]
    rank_patch_counts = [None] * dp_size
    dist.all_gather_object(rank_patch_counts, patch_counts, group=gpc.get_group(ParallelMode.DATA))
    batch_weights, uniform_patches = validation_batch_weights(rank_patch_counts)
    provenance.update({"seed": seed, "batches_per_data_rank": len(batches), "data_parallel_size": dp_size})
    return {
        "batches": batches,
        "provenance": provenance,
        "global_batch_patch_counts": batch_weights,
        "uniform_patch_counts": uniform_patches,
    }


class HeldoutLoRAEvaluator:
    def __init__(self, cached, resume_step):
        self.cached = cached
        self.batch_weights = cached.get("global_batch_patch_counts", [])
        if len(self.batch_weights) != len(cached["batches"]) or any(
            not math.isfinite(weight) or weight <= 0 for weight in self.batch_weights
        ):
            raise ValueError("Validation batches need positive global patch-count weights")
        self.every = int(os.environ.get("LORA_EVAL_EVERY", "50"))
        self.repeats = int(os.environ.get("LORA_EVAL_NOISE_REPEATS", "2"))
        if self.every < 1 or self.repeats < 1:
            raise ValueError("Evaluation interval and noise repeats must be positive")
        self.tracker = PlateauTracker(
            min_steps=int(os.environ.get("LORA_EVAL_MIN_STEPS", "200")),
            patience=int(os.environ.get("LORA_EVAL_PATIENCE", "5")),
            relative_min_delta=float(os.environ.get("LORA_EVAL_REL_MIN_DELTA", "0.01")),
        )
        self.directory = Path(os.environ.get("LORA_EVAL_OUTPUT_DIR", "validation"))
        self.history_path = self.directory / "history.jsonl"
        self.history = []
        if self.history_path.exists():
            for line in self.history_path.read_text().splitlines():
                record = json.loads(line)
                if record["step"] <= resume_step:
                    if record["provenance"] != self.cached["provenance"]:
                        raise ValueError("Validation dataset/seed/parallel layout changed on resume")
                    if record["noise_repeats"] != self.repeats:
                        raise ValueError("Validation noise repeats changed on resume")
                    previous_definition = record.get("metric_definition")
                    if previous_definition != METRIC_DEFINITION and not (
                        previous_definition is None and cached.get("uniform_patch_counts", False)
                    ):
                        raise ValueError("Validation metric definition changed on resume")
                    self.tracker.update(record["step"], record["heldout_flow_matching_loss"])
                    self.history.append(record)

    def due(self, step):
        return step > self.tracker.last_step and (step == 0 or step % self.every == 0)

    def evaluate(self, trainer, step):
        import torch.distributed as dist
        from sensenovalm.core.context import ParallelMode
        from sensenovalm.core.context import global_context as gpc

        # Keep communication hooks, but exclude training accuracy/CE metric mutation.
        hooks = trainer._schedule._hooks
        trainer._schedule._hooks = [hook for hook in hooks if type(hook).__name__ != "SchedulerMetricHook"]
        was_training = trainer._engine.training
        training_mode_by_module = [(module, module.training) for module in trainer.model.modules()]
        amp_eval_flags = [
            (module, module._first_eval_run) for module in trainer.model.modules() if hasattr(module, "_first_eval_run")
        ]
        previous_skip_grad_reduce = trainer.optimizer.skip_grad_reduce
        trainer.optimizer.submit_bcast_async(submit_all=True)
        losses = []
        try:
            trainer.eval()
            data_rank = gpc.get_local_rank(ParallelMode.DATA)
            seed = self.cached["provenance"]["seed"] + data_rank
            with fixed_validation_rng(seed), torch.no_grad():
                for _ in range(self.repeats):
                    for cached_batch, weight in zip(self.cached["batches"], self.batch_weights):
                        result = trainer.execute_schedule(
                            copy.deepcopy(cached_batch),
                            forward_only=True,
                            return_loss=True,
                            return_output_label=False,
                        )
                        metrics = result[-1]
                        if not isinstance(metrics, dict) or "image_gen_loss_t2i" not in metrics:
                            raise RuntimeError("Trainer did not return held-out T2I flow-matching loss")
                        losses.append(float(metrics["image_gen_loss_t2i"].detach().float().item()) * weight)
        finally:
            trainer._schedule._hooks = hooks
            trainer.optimizer.skip_grad_reduce = previous_skip_grad_reduce
            trainer._engine.training = was_training
            for module, training in training_mode_by_module:
                module.training = training
            for module, first_eval_run in amp_eval_flags:
                module._first_eval_run = first_eval_run
        loss = sum(losses) / (sum(self.batch_weights) * self.repeats)
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite held-out flow-matching loss at step {step}")
        # The model divides each local numerator by its batch's mean DP token
        # count. Weight batches by that same count before the final rank mean;
        # this yields a global token mean even for unequal aspect-ratio buckets.
        scalar = torch.tensor(loss, dtype=torch.float64, device=torch.cuda.current_device())
        dist.all_reduce(scalar, op=dist.ReduceOp.AVG)
        result = self.tracker.update(step, scalar.item())
        result.update(
            {
                "provenance": self.cached["provenance"],
                "noise_repeats": self.repeats,
                "metric_definition": METRIC_DEFINITION,
            }
        )
        checkpoint_root = trainer.ckpt_manager.save_ckpt_folder.removeprefix("local:")
        result["checkpoint"] = str(Path(checkpoint_root).resolve() / str(step)) if step > 0 else None
        self.history.append(result)
        if gpc.get_global_rank() == 0:
            self.directory.mkdir(parents=True, exist_ok=True)
            history_temporary = self.history_path.with_suffix(".tmp")
            history_temporary.write_text("".join(json.dumps(record) + "\n" for record in self.history))
            history_temporary.replace(self.history_path)
            summary = {
                **result,
                "status": "validation_plateau" if result["validation_plateau"] else "training",
                "criterion": {
                    "min_steps": self.tracker.min_steps,
                    "patience": self.tracker.patience,
                    "relative_min_delta": self.tracker.relative_min_delta,
                    "eval_every": self.every,
                },
                "limitation": "Loss plateau does not establish image style transfer; matched rendered comparisons are required.",
            }
            path = self.directory / "summary.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(summary, indent=2) + "\n")
            temporary.replace(path)
            print("LORA_HELDOUT_EVAL " + json.dumps(result), flush=True)
        return result

    def finish(self, trainer, *, external_stop=False):
        """Write the stop reason only after checkpoint writes have completed."""
        from sensenovalm.core.context import global_context as gpc

        if gpc.get_global_rank() != 0:
            return
        if not self.history:
            raise RuntimeError("Training finished without any held-out evaluation")
        last = self.history[-1]
        best_path = None
        if self.tracker.best_step > 0:
            best_path = next(
                record["checkpoint"] for record in self.history if record["step"] == self.tracker.best_step
            )
            if not (Path(best_path) / "lora_state.pt").is_file():
                raise RuntimeError(f"Best validation checkpoint is missing: {best_path}")
        report = {
            **last,
            "status": "external_stop"
            if external_stop
            else ("validation_plateau" if last["validation_plateau"] else "step_budget_exhausted"),
            "external_stop_requested": bool(external_stop),
            "stopped_step": trainer.train_state.step_count,
            "best_checkpoint": best_path,
            "best_is_untrained_base": self.tracker.best_step == 0,
            "limitation": "Validation-loss plateau is not evidence of style transfer or visual quality.",
            "criterion": {
                "min_steps": self.tracker.min_steps,
                "patience": self.tracker.patience,
                "relative_min_delta": self.tracker.relative_min_delta,
                "eval_every": self.every,
            },
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "stopping_report.json").write_text(json.dumps(report, indent=2) + "\n")
