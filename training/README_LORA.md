# LoRA fine-tuning (style adapters) for SenseNova-U1 8B

A self-contained recipe for training a small **style LoRA** on top of the
released `SenseNova-U1-8B-MoT-SFT` checkpoint — e.g. Pixar, Studio Ghibli, or
any style you can collect a few hundred example images of.

We adapt the **MoT image-generation path inside the LLM** — LoRA is inserted on
the generation-path **attention and FFN** of every transformer layer:

- attention: `language_model.layers.*.attention.{wq,wk,wv,wo}_mot_gen`
- FFN: `language_model.layers.*.feed_forward_mot_gen.{w1,w2,w3}`

Everything else (the understanding path, the ViT, the MLP adapter, the
flow-matching heads in `fm_modules`) stays frozen. Set `lora_target=gen_attn`
for an attention-only adapter (closer to the original LoRA paper).

> **Note (8B vs A3B):** the 8B LLM has a *dense* generation FFN, so `w1/w2/w3`
> are plain linears and LoRA covers them directly. The A3B variant uses an
> *MoE* generation FFN — its experts are skipped (expert-parallel LoRA is not
> supported), so on A3B only the attention is adapted.

The base stays frozen, so checkpoints are tens of MB rather than tens of GB.
Set up the independent [training environment](README.md#requirements), including
Flash Attention, first. Commands below run from `training/` unless marked as
repository-root commands; inference uses the separate [inference environment](../docs/installation.md).

---

## 1. Prepare the data

Drop your style images into a folder — anything Pillow can open
(`.png/.jpg/.jpeg/.webp/.bmp/.tiff`) is fine.

Optional: drop a sidecar `image.txt` next to each `image.png` containing a
caption — the [Kohya/Civitai](https://github.com/kohya-ss/sd-scripts)
convention. If a sidecar is missing the script can auto-caption with BLIP.
(For Civitai-sourced sets, the curated example-image prompts make good
sidecar captions.)

```bash
# minimum invocation — captions come from the trigger word + sidecar .txt
python tools/prepare_lora_dataset.py \
    --image_dir   /path/to/pixar_images \
    --output_dir  data/pixar_lora \
    --trigger_word "in pixar style" \
    --dataset_name pixar_style \
    --repeat_time 20

# with BLIP auto-captions (recommended for sets without sidecars)
pip install transformers safetensors pillow
python tools/prepare_lora_dataset.py \
    --image_dir   /path/to/pixar_images \
    --output_dir  data/pixar_lora \
    --trigger_word "in pixar style" \
    --auto_caption blip \
    --dataset_name pixar_style \
    --repeat_time 20
```

The script writes:

- `data/pixar_lora/images/` — symlinks (or copies) of the source images.
- `data/pixar_lora/annotations.jsonl` — one JSON object per sample.
- `data/pixar_lora/pixar_style_meta.json` — top-level meta JSON that you point `mm_data_path` at.

A reasonable `repeat_time` for a 100-image set is **20**; for 500 images, **5**.

---

## 2. Launch training

The launcher is a near-copy of `8B.sh` with the LoRA knobs flipped on and the
freeze flags set so only adapters update.

```bash
# point at your data + base checkpoint, then run
export MODEL_NAME_OR_PATH=/path/to/SenseNova-U1-8B-MoT-SFT
export VOCAB_FILE=/path/to/qwen3/tokenizer
export TOKENIZER_PATH=/path/to/qwen3/tokenizer
export mm_data_path=data/pixar_lora/pixar_style_meta.json

bash shell/train_u1/8B_lora.sh
```

Override anything else from the command line — these are the knobs most
worth tweaking:

| Env var               | Default              | Notes |
|-----------------------|----------------------|-------|
| `lora_r`              | `32`                 | Rank. 16–32 is the usual range. |
| `lora_alpha`          | `32`                 | Effective scale = `alpha / r`. `alpha == r` → scale 1.0. |
| `lora_dropout`        | `0.0`                | Set to 0.05 if you see overfitting on a small set. |
| `lora_target`         | `gen_attn_ffn`       | `gen_attn_ffn` = attention + FFN; `gen_attn` = attention only. |
| `lora_target_prefixes`| `language_model.layers.` | Comma-separated qualname prefixes to adapt. |
| `lr`                  | `1e-4`               | LoRA is more LR-tolerant than full fine-tunes — 1e-4 to 5e-4 are all reasonable. |
| `total_steps`         | `5000`               | For ~100 images × repeat_time=20, 3-5k steps usually converges. |

A successful run prints, soon after start-up:

```
[LoRA] wrapped N Linear layers; trainable=<trainable parameters> / total=<local parameters> (<percentage>%)
```

If `trainable=0`, double-check `lora_target` / `lora_target_prefixes` and the
`target_leaf_names` list in the config — your model variant might use a
different naming convention.

Checkpoints land in `RUN/$JOB_NAME/<step>/lora_state.pt` instead of the usual
multi-shard model dump. The configured storage prefix is `local:RUN/$JOB_NAME`;
there is no timestamp directory between the job name and checkpoint step.
When `TRAIN_WORK_DIR` is set, `RUN/` is relative to that directory.

---

## 3. Export and use an adapter

```bash
python tools/export_lora_to_hf.py \
    --src RUN/sensenovau1_8b_lora_pixar/<step>/lora_state.pt \
    --tgt outputs/pixar_lora \
    --format both \
    --base_model_name_or_path /path/to/SenseNova-U1-8B-MoT-SFT
```

Choose the export format for the loader you use:

| `--format` | Files under `--tgt` | Loader |
|---|---|---|
| `peft` (default) | `adapter_model.safetensors`, `adapter_config.json` | `PeftModel.from_pretrained` |
| `native` | `lora.safetensors` | The reference inference scripts' `--lora_path` |
| `both` | All three files | Either loader |

The exporter converts both tensor keys and PEFT `target_modules` to the HF
model layout. For example, `language_model.layers.0.attention.wq_mot_gen`
becomes `language_model.model.layers.0.self_attn.q_proj_mot_gen`. Generation
FFN `w1/w2/w3` become `mlp_mot_gen.gate_proj/down_proj/up_proj` respectively.
The supported targets are generation attention and dense FFN modules;
unsupported targets, incomplete A/B pairs, and inconsistent rank metadata
cause export to fail. No manual renaming is needed.

For PEFT, initialize the **full HF NEOChatModel** from the same base weights
used for training, then load the adapter directory:

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "outputs/pixar_lora")
```

For the reference T2I CLI, pass the **native file**. It stores `lora_down`,
`lora_up`, and each module's `alpha`, preserving the trained `alpha / r` scale.
The `--base_model_name_or_path` export option is metadata; it does not select
or load the inference base model.

```bash
# From the repository root, using the inference environment:
.venv/bin/python examples/t2i/inference.py \
    --model_path /path/to/SenseNova-U1-8B-MoT-SFT \
    --lora_path training/outputs/pixar_lora/lora.safetensors \
    --prompt "A small woodland cottage, in pixar style" \
    --num_steps 50 \
    --output outputs/pixar_lora.png
```

The export mapping and native merge have CPU regression coverage. This recipe
does not establish convergence or image quality for a newly trained adapter.

---

## 4. Short SCO validation on PAI or x2i

[`scripts/run_lora_sco.sh`](../scripts/run_lora_sco.sh) submits a short
training → resume → export check. It requires an authenticated `sco` CLI,
the training environment with Flash Attention, and model/data files readable
on the worker's shared storage. Defaults are `pai-workspace` / `pai`,
priority `HIGHEST`, quota `spot`, one worker node, and two GPUs
(`N6lS.Iu.I80.2`). The worker uses rank/alpha 8, generation attention + FFN,
and a reduced image/token budget. It trains three optimizer steps, restores
the checkpoint and optimizer, and performs one additional step.

```bash
# From the repository root. Choose a fresh OUTPUT_ROOT for each submission.
export MODEL_PATH=/path/to/SenseNova-U1-8B-MoT-SFT
export DATA_META="$PWD/training/data/pixar_lora/pixar_style_meta.json"
export OUTPUT_ROOT="$PWD/training/RUN/lora_validation/pixar_smoke_$(date +%Y%m%d_%H%M%S)"

bash scripts/run_lora_sco.sh --dry-run
bash scripts/run_lora_sco.sh --submit
```

`--dry-run` validates local input paths and prints the submission command.
`--submit` creates the run directory and submits the job; it does not wait
for training to finish. The script sets only the newly created run directory
to mode `1777` so the worker's mapped UID can write there. Existing parent
directories must already be traversable by that UID; their permissions are
not changed. Choose an accessible `OUTPUT_ROOT` if a parent is restricted.

An x2i cluster can be selected if it is actually available in the chosen
workspace. For example, when workspace `aigc` provides cluster `x2i`:

```bash
AEC2_NAME=x2i WORKSPACE_NAME=aigc bash scripts/run_lora_sco.sh --dry-run
```

This is a configuration example, not a verified available cluster: the current
SCO account's cluster listing did not include x2i, and its worker-spec lookup
returned not found. Confirm access and a compatible `WORKER_SPEC` before
changing `--dry-run` to `--submit`.

Useful overrides are `PYTHON_BIN` (default `training/.venv/bin/python`),
`NPROC_PER_NODE` (`1`, `2`, `4`, or `8`), `SMOKE_STEPS` (default `3`), and
`RESUME_STEPS` (default `1`). Cluster-specific image and storage settings
can be supplied through `CONTAINER_IMAGE` and `STORAGE_MOUNT`.
If omitted, `OUTPUT_ROOT` is `training/RUN/lora_validation/$JOB_NAME` under the
repository, with an automatically generated SCO job name.

The worker writes these artifacts under `OUTPUT_ROOT`:

- `submission.txt`, `validation.log`, `initial.log`, and `resumed.log` —
  submission response and execution logs.
- `environment.json` — dependency versions, GPU/driver details, repository
  commit, and source hashes.
- `RUN/initial/3/lora_state.pt` and `RUN/resumed/4/lora_state.pt` — default
  initial and resumed checkpoints; the step directories change with overrides.
- `adapter/` — both PEFT files and native `lora.safetensors`.
- `checkpoint_validation.json` — saved tensor, resumed-update, export, and
  sampled native-loader checks.

A successful worker prints `LORA_VALIDATION_SUCCEEDED`. Inspect the job status,
logs, and report to determine the result; a successful submission alone is not
a completed validation. The check does not run full-model T2I inference or
measure image quality.

---

## 5. Limitations / gotchas

- Only the **generation** path is adapted; the understanding branch
  (CE-supervised) is fully frozen, so don't expect this LoRA to change
  captioning behavior.
- Under ISP weight-parallel (`wp_size=8`) the base linears are sharded, but
  each LoRA branch is built at the *full* layer dimensions and replicated on
  every rank (its gradients are reduced through the existing replica-param
  machinery, via the `fm_modules` param group). Cumulative HBM is `wp_size ×`
  per adapter — negligible at r=32.
- Requires `pp_size=1` (asserted): the targeted layers must all live on one
  pipeline stage.
- On the A3B variant the generation FFN is MoE; its experts are skipped, so
  only the attention gets LoRA there. Use the 8B (dense FFN) for full
  attention + FFN coverage.
- Resuming (`auto_resume=true` or pointing `load_ckpt_folder` at a LoRA
  checkpoint) restores `lora_state.pt` instead of full model shards — the
  run must use the same `lora_*` settings, otherwise adapter shapes won't
  match.
- EMA is disabled under LoRA (it would shadow-copy and average the frozen
  base for no benefit).

---

## 6. U1.6 training at 2048 × 2048 with held-out evaluation

[`scripts/run_lora_style_sco.sh`](../scripts/run_lora_style_sco.sh) submits the
full training, continuation, export, and image-comparison workflow. This section
describes its configured behavior; it does not establish a completed GPU run,
convergence, or successful style transfer. Use each run's logs, validation
history, and rendered comparisons to determine its outcome.

### Base checkpoint and environments

Use the original sharded BF16
[`sensenova/SenseNova-U1.6-8B-MoT`](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT/tree/b641e964da3ff6f39a9d8677b92bbd5312ce82c7),
pinned to revision `b641e964da3ff6f39a9d8677b92bbd5312ce82c7`, with its matching
configuration and tokenizer files. The
[U1.6 training configuration](configs/sensenovavl_qwen3_gen/sensenovau1_6_8b_mot_lora.py)
reuses the existing U1.5 architecture, including the convolutional pixel head,
and reads generation/noise settings from the U1.6 checkpoint. Architecture
compatibility does not substitute U1.5 weights for the requested U1.6 base.
Only generation-path attention/FFN LoRA parameters are trained; the pretrained
base, including the pixel head, stays frozen.

Training uses `training/.venv/bin/python` with the independent training
dependencies and Flash Attention. Image generation uses `.venv/bin/python`
with the separate inference dependencies. Both environments and all model/data
paths must be readable from the SCO worker's shared mount.

The launcher requires `source_revision.json` beside the model files. Download
the pinned source and record its provenance after a successful download:

```bash
# All commands in this section run from the repository root.
export MODEL_PATH=/path/on/shared/storage/SenseNova-U1.6-8B-MoT
export MODEL_REVISION=b641e964da3ff6f39a9d8677b92bbd5312ce82c7
.venv/bin/python - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id = "sensenova/SenseNova-U1.6-8B-MoT"
revision = os.environ["MODEL_REVISION"]
directory = Path(os.environ["MODEL_PATH"]).resolve()
snapshot_download(repo_id, revision=revision, local_dir=str(directory))
(directory / "source_revision.json").write_text(
    json.dumps({"repo_id": repo_id, "revision": revision}, indent=2) + "\n"
)
PY
```

### Prepare the local sticker dataset

The current user-provided dataset contains 49 **512 × 512 RGBA** stickers.
Its transparent pixels contain hidden RGB colors, so dropping the alpha channel
would introduce false backgrounds. The preparation tool composites onto white,
preserves the complete image, and uses Lanczos resizing to produce
**2048 × 2048 RGB** images. Non-square inputs are padded on white without
cropping. These are upsampled training images, not native 2K sources; resizing
does not create new image detail.

The checked-in caption overrides describe the visible content and retain
`Sticker of a disney_princess.` as the trigger. They correct truncated captions
and descriptions of hidden RGB backgrounds while preserving the original
captions in the manifest. The holdout configuration selects 8 diverse images;
the remaining 41 are used for training. Exact duplicates are removed and
near-duplicate groups cannot cross the split. The source images are untouched.

```bash
# Preparation refuses a nonempty output directory. Reuse existing prepared
# files, or select a fresh DATA_ROOT when regenerating them.
export DATA_ROOT="$PWD/training/data/disney_princess_lora_2k"
training/.venv/bin/python training/tools/prepare_lora_2k_dataset.py \
    --input-meta training/data/disney_princess_lora/disney_princess_meta.json \
    --output-dir "$DATA_ROOT" \
    --captions-json training/configs/lora/disney_princess_captions.json \
    --validation-ids-json training/configs/lora/disney_princess_holdout.json \
    --size 2048 --validation-count 8 --seed 20261128 --repeat-time 40
```

These inputs are local user data and are not included in a clean checkout.
The output includes `train_meta.json` (41 images, repeat 40), `val_meta.json`
(8 images, no repetition), `manifest.jsonl`, `dataset_report.json`, and
`source_contact_sheet.jpg`. The manifest records source/output hashes, source
dimensions, transformations, split membership, and original/corrected captions.
For another dataset, supply its own metadata, captions, and holdout IDs.

### Submit and continue until the validation criterion is met

Defaults are one PAI node with **8 × 80 GB GPUs** (`N6lS.Iu.I80.8`), workspace
`pai-workspace`, cluster `pai`, priority `HIGHEST`, and `spot` quota. This is a
requested allocation, not a measured minimum memory requirement. The model
uses ISP weight parallelism, rank/alpha 32 LoRA, learning rate `1e-4`, and a
constant learning rate after warmup. Each packed sequence contains one 2K
image: 4096 image tokens plus caption/template tokens fit the 8192-token budget.

```bash
export OUTPUT_ROOT="$PWD/training/RUN/lora_style/u16_2k_$(date +%Y%m%d_%H%M%S)"
bash scripts/run_lora_style_sco.sh --dry-run
bash scripts/run_lora_style_sco.sh --submit
```

`--dry-run` checks local prerequisites and prints the SCO command; it does not
train. `--submit` creates the run directory and submits real training, but does
not wait for the job. `MODEL_PATH`, `DATA_ROOT`, and `OUTPUT_ROOT` are forwarded
to the worker. Training outputs go into the fresh output directory, which
the launcher makes writable by its mapped UID. Existing parent permissions are
not changed.

The default stopping rule is based on **held-out flow-matching loss**:

- Evaluate the untrained base at step 0 and every **50 optimizer steps** on
  the fixed 8-image holdout, with fixed random streams and **2 noise repeats**.
  Validation restores the training random streams afterward.
- Track the absolute lowest validation loss separately from the stopping rule.
  A meaningful improvement is a relative loss reduction of more than **1%**
  from the last meaningful improvement; smaller gains can still select a new
  best checkpoint.
- Stop after at least **200 steps** and **5 consecutive evaluations** without
  a meaningful improvement. The report calls this `validation_plateau`.
- `MAX_STEPS=2000` is a stage budget. If a stage ends with
  `step_budget_exhausted`, the worker restores the adapter, optimizer, and
  data state, retains the validation history, adds another 2000 steps to the
  total budget, and continues. Reaching 2000 steps alone is not convergence.
  An external stop before the stage budget is not silently overridden.

The corresponding overrides are `LORA_EVAL_EVERY`, `LORA_EVAL_MIN_STEPS`,
`LORA_EVAL_PATIENCE`, `LORA_EVAL_REL_MIN_DELTA`,
`LORA_EVAL_NOISE_REPEATS`, and `MAX_STEPS`. Keep the dataset, validation seed,
parallel layout, and noise-repeat count unchanged across continuation.

For an optional short compatibility check, use a separate output directory:

```bash
PREFLIGHT_ONLY=1 MAX_STEPS=2 LORA_EVAL_EVERY=1 \
    OUTPUT_ROOT="$PWD/training/RUN/lora_style/u16_preflight_$(date +%Y%m%d_%H%M%S)" \
    bash scripts/run_lora_style_sco.sh --submit
```

This runs 2 real training steps, restores the checkpoint for 2 more steps,
exports and validates the resulting adapter, then loads it for one actual
2048 × 2048 render with only 2 sampling steps. It checks training/resume/export/
inference compatibility; the short run and 2-step image do not establish
convergence or visual quality. Outputs include `preflight_adapter/` and
`preflight_render/`, and successful completion prints
`TRAINING_RESUME_AND_INFERENCE_PREFLIGHT_COMPLETE`. Formal training defaults
to `PREFLIGHT_ONLY=0` and retains the full comparison workflow below.

If step 0 remains the best validation result, `best_is_untrained_base=true`
and `best_checkpoint=null`. The worker correctly uses the baseline images for
that result and still exports/renders the last trained checkpoint; it does not
invent a best adapter. When the best and last trained checkpoints are identical,
their exports and renders are reused.

### Compare rendered style and inspect the evidence

After stopping, the worker renders the frozen U1.6 base and the best/last trained
adapters using the same 16 prompts, seeds, **2048 × 2048** dimensions, and
sampling settings. There are 8 held-out captions, 6 new combinations (including
male and animal subjects), and 2 prompts without the trigger. Defaults are
50 sampling steps, CFG 4, timestep shift 3, SDPA, and no prompt enhancement.
`RENDER_STEPS` and `ATTN_BACKEND` change both sides of the comparison.

Each render has a JSON sidecar with model revision, adapter hash, image hash,
prompt/seed, and runtime settings. The summary rejects stale prompts/seeds,
mismatched settings, altered image hashes, a baseline containing an adapter,
or an adapted result without adapter provenance. It creates reference/base/LoRA
contact sheets and a JSON report. Pixel change measures whether the adapter
changed the output; dHash is only a coarse screen for copied training content.
**Neither is an automatic style score or proof of successful style transfer.**

Inspect all held-out and novel comparisons for the source style's dark outlines,
expressive cartoon faces, vivid flat colors, restrained shading, white sticker
edges, and clean backgrounds. Also check requested subjects/objects/actions,
anatomy, lettering, and repetitive compositions. The no-trigger portrait and
photographic landscape controls reveal whether the adapter imposes its style
beyond the trigger. A loss plateau must be interpreted together with these
visual checks; it does not by itself establish the desired image quality.

Key artifacts under `OUTPUT_ROOT` are:

- `environment.json`, `run.log`, `train_stage_*.log`, and `continuation.log`
  (when continued): source/model/data provenance and execution records.
- `validation/history.jsonl`, `validation/summary.json`, and
  `validation/stopping_report.json`:
  every validation result, current criterion, stop reason, and best step.
- `RUN/training/<step>/lora_state.pt` and `selected_checkpoints.json`:
  saved adapters and the selected best/last paths.
- `adapters/best/` and `adapters/last/` where applicable: native/PEFT exports
  and export-validation reports.
- `renders/baseline/`, `renders/best/`, `renders/last/`, `render_logs/`, and
  `comparisons/<phase>/comparison_report.json`: full-resolution images,
  sidecars, inference logs, and visual-review sheets.

`STYLE_TRAINING_AND_RENDERING_COMPLETE` means the worker finished its training
and rendering workflow. Confirm the recorded stop reason and review the actual
images before concluding that the style transferred.
