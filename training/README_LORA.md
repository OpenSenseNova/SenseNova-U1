# Text-to-image LoRA training

Train style adapters on `SenseNova-U1-8B-MoT-SFT` or
`SenseNova-U1.6-8B-MoT` with the launchers below. Set up the independent
[training environment](README.md#requirements), including Flash Attention,
first. Inference uses the separate [inference environment](../docs/installation.md).
Commands run from `training/` unless marked otherwise. Replace example paths
with local model and data paths.

LoRA adapts generation-path attention and dense FFN projections in the LLM.
The base model, understanding path, vision encoder, adapter MLP, and
flow-matching/pixel heads remain frozen. `lora_target=gen_attn` limits adaptation
to generation attention; the default is `gen_attn_ffn`.

## Prepare data

For a folder of images, put a caption in a matching `.txt` sidecar when
available. The trigger phrase is prepended to each caption:

```bash
python tools/prepare_lora_dataset.py \
    --image_dir /path/to/style_images \
    --output_dir data/custom_style \
    --trigger_word "in custom style" \
    --dataset_name custom_style \
    --repeat_time 1
```

This writes image links, `annotations.jsonl`, and `custom_style_meta.json`.
Use `--auto_caption blip` for automatic captions when sidecars are unavailable;
review those captions before training. `--no_symlink` copies images instead.

To sample a fixed train/validation split from dataset metadata, use
[`prepare_lora_style_subset.py`](tools/prepare_lora_style_subset.py):

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python tools/prepare_lora_style_subset.py \
    --input-meta data/custom_style/custom_style_meta.json \
    --output-dir data/custom_style_split \
    --dataset-name custom_style \
    --train-count 1000 --validation-count 64 --seed 42 \
    --repeat-time 1 --target-pixels 4194304
```

Choose counts that fit your source collection and a fresh output directory.
Repeat `--input-meta` to combine metadata files, including different languages.
Metadata maps dataset names to `root`, `annotation`, `length`, and `task`;
annotations contain one image and one human caption per record.
Captions referring to the same source image stay in the same split. Exact
visible-pixel duplicates among selected candidates are excluded; review near
duplicates separately. Counts refer to unique images, so multilingual captions
can produce more annotation records than images.

RGB sources without EXIF rotation are symlinked without modifying their bytes;
other inputs are normalized to visible RGB pixels. The tool does not resize or
crop images. `--target-pixels` records downstream output dimensions; training
performs the resize. Use `--copy-images` if symlinks are unsuitable.
The outputs include `train_meta.json`, `val_meta.json`, split annotations, and
`eval_prompts.jsonl`. Keep source data and generated artifacts local.

## Launch training

Use matching weights, configuration, and tokenizer files for the selected base.
The U1.6 recipe uses its pixel head and checkpoint generation/noise settings;
sharing an architecture with U1.5 does not make the weights interchangeable.

### U1.6 8B with a 2K pixel-area budget

```bash
export MODEL_NAME_OR_PATH=/path/to/SenseNova-U1.6-8B-MoT
export mm_data_path="$PWD/data/custom_style_split/train_meta.json"
export JOB_NAME=custom_style_u16
export NPROC_PER_NODE=8 wp_size=8
export lora_r=32 lora_alpha=32 lr=1e-4
export total_steps=1000 init_steps=20
export LORA_RESOLUTION_MODE=native_area
export max_pixels_gen=4194304 min_pixels_gen=4068474

bash shell/train_u1/U1.6_8B_lora.sh
```

The default `native_area` policy resizes the complete image to approximately
2048² pixels while preserving its aspect ratio up to 32-pixel alignment. It
does not crop or pad to a square. `square_crop` is an explicit alternative.
U1.6 packs one image per sequence; the default 8192-token budget leaves room
for approximately 4096 image tokens and caption/template tokens. Check long
captions against that budget.

The launcher defaults to `training/.venv/bin/python`; override `PYTHON_BIN`
to use another compatible training environment. It uses the model directory
for `VOCAB_FILE` and `TOKENIZER_PATH` unless explicitly overridden.

### Original U1 8B SFT

```bash
export MODEL_NAME_OR_PATH=/path/to/SenseNova-U1-8B-MoT-SFT
export VOCAB_FILE=/path/to/matching/tokenizer
export TOKENIZER_PATH="$VOCAB_FILE"
export mm_data_path="$PWD/data/custom_style_split/train_meta.json"
export JOB_NAME=custom_style_u1
export PYTHON_BIN="$PWD/.venv/bin/python"

bash shell/train_u1/8B_lora.sh
```

This launcher has a smaller default generation pixel budget (256²–512²) and
5000 total steps. Set training limits explicitly for your dataset.

### Main settings

| Environment variable | U1.6 default | Purpose |
| --- | --- | --- |
| `lora_r`, `lora_alpha` | `32`, `32` | Rank and scale; effective scale is `alpha / r`. |
| `lora_dropout` | `0.0` | Dropout on the LoRA branch. |
| `lora_target` | `gen_attn_ffn` | Generation attention + FFN, or `gen_attn`. |
| `lr`, `init_steps` | `1e-4`, `20` | Learning rate and warmup steps. |
| `total_steps` | `1000` | Total optimizer-step budget, including resumed steps. |
| `grad_accm` | `1` | Gradient accumulation. |
| `checkpoint_every` | `100` | Checkpoint interval. |
| `seq_len`, `max_sample_tokens` | `8192`, `8192` | Packed and per-sample token limits. |
| `NPROC_PER_NODE`, `wp_size` | `8`, `NPROC_PER_NODE` | Local processes and weight parallel size. |
| `TRAIN_WORK_DIR` | `training/` | Existing working directory for training outputs. |

The default process count is a topology setting, not a minimum-memory claim.
Match parallel settings to the available hardware. LoRA requires `pp_size=1`;
EMA is disabled. Dense 8B FFN projections are supported; MoE experts are not.

Check the startup `[LoRA] wrapped ... trainable=...` message for a nonzero
trainable count. Adapter checkpoints are written to
`RUN/$JOB_NAME/<step>/lora_state.pt` beneath the working directory, alongside
the state needed to resume. If using `TRAIN_WORK_DIR`, use absolute input paths.

## Fixed held-out validation

Set these variables **before launching training** to enable validation:

```bash
export VAL_DATA_META="$PWD/data/custom_style_split/val_meta.json"
export LORA_EVAL_OUTPUT_DIR="$PWD/RUN/$JOB_NAME/validation"
export LORA_EVAL_SEED=42 LORA_EVAL_EVERY=100
export LORA_EVAL_NOISE_REPEATS=2
export LORA_EVAL_MIN_STEPS=500 LORA_EVAL_PATIENCE=5
export LORA_EVAL_REL_MIN_DELTA=0.01
```

Validation metadata must use `task=t2i`, `repeat_time=1`, and an accurate
annotation length. The total annotation-record count must be divisible by
the data-parallel world size. Use a distinct validation output directory for
each run. Without `VAL_DATA_META`, held-out validation is disabled.

The evaluator caches one pass of held-out CPU batches and uses fixed random
streams, restoring training randomness afterward. It measures token-weighted
flow-matching loss at step 0 and the configured interval. The absolute lowest
loss selects the best checkpoint; patience tracks improvements larger than
`LORA_EVAL_REL_MIN_DELTA`. Training stops once the minimum step count and
patience condition are both met. Reaching `total_steps` alone is not convergence.
If step 0 is best, there is no trained best adapter.

Use the local validation history and stopping record to select a checkpoint.
A loss plateau does not establish style fidelity or image quality: compare
base/adapter images using identical prompts, seeds, sizes, and sampling settings,
including held-out subjects and prompts without explicit style words.

## Resume

Keep the base model, data, LoRA settings, parallel layout, and validation
configuration unchanged. To restore the latest checkpoint in the same run,
retain `JOB_NAME` and the working directory, raise the total budget as needed,
and rerun the matching launcher:

```bash
auto_resume=true resume_ds=true total_steps=2000 \
    bash shell/train_u1/U1.6_8B_lora.sh
```

To select a checkpoint explicitly, provide its directory with the `local:`
storage prefix and restore all saved state:

```bash
auto_resume=false resume_ds=true load_optimizer=all \
    MODEL_ONLY_FOLDER="local:$PWD/RUN/$JOB_NAME/500" total_steps=2000 \
    bash shell/train_u1/U1.6_8B_lora.sh
```

`total_steps` is the cumulative target, not the number of additional steps.
Preserve `LORA_EVAL_OUTPUT_DIR` to reuse validation history; changing its
dataset, seed, parallel layout, or noise-repeat count invalidates continuation.

## Export, validate, and infer

Export a selected checkpoint, using the same base model as training:

```bash
python tools/export_lora_to_hf.py \
    --src RUN/custom_style_u16/500/lora_state.pt \
    --tgt outputs/custom_style_lora \
    --format both \
    --base_model_name_or_path /path/to/SenseNova-U1.6-8B-MoT

python tools/validate_lora_checkpoint.py \
    --checkpoint RUN/custom_style_u16/500/lora_state.pt \
    --export-dir outputs/custom_style_lora
```

Replace `500` with an existing checkpoint step. The CPU validator checks finite
tensors, checkpoint/export equivalence, and sampled native-loader behavior.
Add `--previous-checkpoint` to check that a resumed checkpoint advanced and
changed adapter weights. It does not assess generated-image quality.

`--format native` writes `lora.safetensors` for the reference CLI.
`--format peft` writes `adapter_model.safetensors` and `adapter_config.json` for
`PeftModel.from_pretrained`; `both` produces all three files and is required by
the validator. The exporter maps training keys to the HF model layout and
preserves the trained `alpha / r` scale. Its base-model argument records metadata;
it does not load or select the inference base.

```bash
# From the repository root, using the inference environment:
.venv/bin/python examples/t2i/inference.py \
    --model_path /path/to/SenseNova-U1.6-8B-MoT \
    --lora_path training/outputs/custom_style_lora/lora.safetensors \
    --prompt "A corgi in a small garden, in custom style" \
    --width 1664 --height 2496 --seed 42 \
    --num_steps 50 --cfg_scale 4 --timestep_shift 3 \
    --output outputs/custom_style_lora.png
```

For the matching baseline, omit `--lora_path` and change only the output path.
See the [CLI reference](../examples/README.md#text-to-image) for batched JSONL
prompts, per-image dimensions, and memory options. Keep experiment images,
comparisons, and run records local rather than adding them to this guide.
