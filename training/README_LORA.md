# LoRA fine-tuning (style adapters) for SenseNova-U1 8B

A self-contained recipe for training a small **style LoRA** on top of the
released `SenseNova-U1-8B-MoT-SFT` checkpoint — e.g. Pixar, Studio Ghibli, or
any style you can collect a few hundred example images of.
For `SenseNova-U1.6-8B-MoT`, use the [U1.6 recipe](#6-u16-training-with-a-native-aspect-ratio-2k-area-budget)
below; it preserves source aspect ratios with an approximately 2048²-pixel budget.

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
| `total_steps`         | `5000`               | Generic launcher budget; reaching it does not establish convergence. |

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

## 6. U1.6 training with a native aspect ratio 2K area budget

[`scripts/run_lora_style_sco.sh`](../scripts/run_lora_style_sco.sh) submits the
full training, continuation, export, and image-comparison workflow. This section
describes the current configuration and, separately, the historical square-image
run below. Use each run's logs, validation history, and rendered comparisons to
determine its outcome. A completed older run does not validate a new dataset or
resolution policy.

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

### Preserve aspect ratio within an approximately 2048²-pixel budget

The U1.6 default is `LORA_RESOLUTION_MODE=native_area`, with
`max_pixels_gen=4194304` and `min_pixels_gen=4068474`
(`int(0.97 * 4194304)`). Native preprocessing resizes the complete image with
both dimensions aligned to 32 pixels; it does not crop or pad to a square.
Alignment can slightly change the aspect ratio. For the current source sizes:

| Source width × height | Training / held-out output width × height |
| --- | --- |
| 1360 × 2048 | 1664 × 2496 |
| 2048 × 1360 | 2496 × 1664 |
| 2048 × 2048 | 2048 × 2048 |

The two rectangular outputs have 4,153,344 pixels each. Here “2K” refers to
the pixel-area budget, not a requirement that both edges equal 2048.
`LORA_RESOLUTION_MODE=square_crop` explicitly selects square cropping for a
workflow that needs it; it is not the policy used for the three styles below.

The U1.6 configuration sets `data.native_image_count_limit=1`. This makes native
packing yield one image per sequence even when two slightly smaller images and
their captions would fit inside 8192 tokens. Other native-resolution training
configurations retain the previous 32768-image cap unless they opt into this
setting. With DP 8 and `grad_accm=1`, each optimizer update consumes 8
image-caption records.

### Prepare bilingual subsets from one or more metadata files

[`prepare_lora_style_subset.py`](tools/prepare_lora_style_subset.py) groups
captions by source image before choosing the train/validation split. Repeat
`--input-meta` to combine English and Chinese metadata for the same style.
Prepare each style independently: `dunhuang_apsara`, `3d_cute`, and
`bw_lineart` must have separate output directories and training runs.

```bash
# Repository root; source metadata paths are examples to replace with your files.
export STYLE=dunhuang_apsara
export DATA_ROOT="$PWD/training/data/style_lora_1k/${STYLE}"
PYTHONPATH=training training/.venv/bin/python training/tools/prepare_lora_style_subset.py \
    --input-meta /path/to/dunhuang_apsara_en_meta.json \
    --input-meta /path/to/dunhuang_apsara_zh_meta.json \
    --output-dir "$DATA_ROOT" --dataset-name "$STYLE" \
    --train-count 1000 --validation-count 64 --seed 20261128 \
    --repeat-time 1 --target-pixels 4194304

training/.venv/bin/python training/tools/build_lora_style_prompts.py \
    --data-root "$DATA_ROOT" --style "$STYLE" \
    --spec training/configs/lora/style_suite_prompts.json
```

The current three datasets each contain **1000 unique training images** and
**64 unique held-out images**. Keeping both language captions produces
**2000 training records and 128 validation records**, with `repeat_time=1`.
The two captions of an image always stay in the same split. They are two
conditioning examples, not two independent images. Exact visible-pixel
duplicates among selected candidates are excluded; near-duplicate images still
need review.

All 1064 selected images in each current dataset are RGB sources reused through
**symlinks to their original bytes**. Preparation does not resize, crop, or pad
them. `--target-pixels` records the downstream native target dimensions; actual
resizing happens in training. For other inputs requiring alpha compositing or
EXIF correction, the tool records RGB normalization instead of claiming an
unchanged-byte symlink. Original files remain untouched.

Train and validation annotation records are independently shuffled once using
seeds `20461128` and `20561128`, derived from the selection seed. This mixes
paired English/Chinese captions before the loader's fixed worker sharding.
The loader does not reshuffle each epoch: `replacement=true` restarts the
exhausted dataset stream. Reports record the shuffle strategy and annotation
hashes. The current selected captions were checked to be below 512 tokenizer
tokens; that observation does not apply to arbitrary replacement datasets.
Recheck their caption/template budget before training.

Outputs include `train_meta.json`, `val_meta.json`, `train/annotations.jsonl`,
`val/annotations.jsonl`, `manifest.jsonl`, `source_index.jsonl`,
`dataset_report.json`, `source_contact_sheet.jpg`, and `eval_prompts.jsonl`.
Source data are local inputs and are not included in a clean checkout.
The [prompt builder](tools/build_lora_style_prompts.py) expands the eight held-out prompts into the 24-case suite
described below. Its checked-in style scenarios live in
[`style_suite_prompts.json`](configs/lora/style_suite_prompts.json).

### Historical square-image sticker preparation

The earlier Disney sticker experiment used 49 **512 × 512 RGBA** stickers.
Its transparent pixels contain hidden RGB colors, so dropping the alpha channel
would introduce false backgrounds. The preparation tool composites onto white,
preserves the complete image, and uses Lanczos resizing to produce
**2048 × 2048 RGB** images. Non-square inputs are padded on white without
cropping. These are upsampled training images, not native 2K sources; resizing
does not create new image detail. This historical square-image preparation is
**not used for the three style datasets above**, whose source aspect ratios
and bytes are preserved.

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
For the three bilingual datasets, use the subset preparation tool above rather
than this sticker-specific transformation.

### Submit and continue until the validation criterion is met

Defaults are one PAI node with **8 × 80 GB GPUs** (`N6lS.Iu.I80.8`), workspace
`pai-workspace`, cluster `pai`, priority `HIGHEST`, and `spot` quota. This is a
requested allocation, not a measured minimum memory requirement. The model
uses ISP weight parallelism, rank/alpha 32 LoRA, learning rate `1e-4`, and a
constant learning rate after 20 warmup steps. Each packed sequence contains
one image with approximately 4096 generation tokens plus caption/template
tokens, within the 8192-token budget. This section's three-style runs use the
following explicit overrides; the launcher's older defaults remain every 50
steps / minimum 200 steps for the small sticker recipe.

```bash
export STYLE=dunhuang_apsara
export DATA_ROOT="$PWD/training/data/style_lora_1k/${STYLE}"
export OUTPUT_ROOT="$PWD/training/RUN/lora_style/u16_${STYLE}_$(date +%Y%m%d_%H%M%S)"
export LORA_RESOLUTION_MODE=native_area min_pixels_gen=4068474 max_pixels_gen=4194304
export LORA_EVAL_MIN_STEPS=500 LORA_EVAL_EVERY=100 LORA_EVAL_PATIENCE=5
export LORA_EVAL_REL_MIN_DELTA=0.01 LORA_EVAL_NOISE_REPEATS=2
export WARMUP_STEPS=20 MAX_STEPS=2000 lr=1e-4 lora_r=32 lora_alpha=32
bash scripts/run_lora_style_sco.sh --dry-run
bash scripts/run_lora_style_sco.sh --submit
```

`--dry-run` checks local prerequisites and prints the SCO command; it does not
train. `--submit` creates the run directory and submits real training, but does
not wait for the job. `MODEL_PATH`, `DATA_ROOT`, and `OUTPUT_ROOT` are forwarded
to the worker. Training outputs go into the fresh output directory, which
the launcher makes writable by its mapped UID. Existing parent permissions are
not changed.

For these three runs, the stopping rule is based on **held-out flow-matching loss**:

- Evaluate the untrained base at step 0 and every **100 optimizer steps** on
  all 128 bilingual records from the fixed 64-image holdout, with fixed random
  streams and **2 noise repeats**. Each data rank caches 16 CPU batches.
  Validation restores the training random streams afterward.
- Track the absolute lowest validation loss separately from the stopping rule.
  A meaningful improvement is a relative loss reduction of more than **1%**
  from the last meaningful improvement; smaller gains can still select a new
  best checkpoint.
- Stop after at least **500 steps** and **5 consecutive evaluations** without
  a meaningful improvement. The report calls this `validation_plateau`.
  The counter starts before step 500; 500 is the earliest permitted stop,
  not the start of a second patience window.
- `MAX_STEPS=2000` is a stage budget. If a stage ends with
  `step_budget_exhausted`, the worker restores the adapter, optimizer, and
  data state, retains the validation history, adds another 2000 steps to the
  total budget, and continues. Reaching 2000 steps alone is not convergence.
  An external stop, including one exactly at the stage boundary, prevents
  automatic continuation.

At 8 records per step, a pass over the 2000 bilingual records takes about
250 optimizer steps. The minimum 500 steps represents two record passes,
or roughly four appearances per unique image. A 2000-step segment represents
eight passes; it is a continuation budget, not a prescribed number of epochs.

The metric is a **global token-weighted mean** over all held-out images and
noise repeats. Model normalization uses floating-point token counts so an
unequal-area DP batch cannot truncate a fractional mean count. The evaluator
then weights each validation batch by its generation-patch count before the
final rank average, preventing unequal native-area batches from receiving
equal weight accidentally. `metric_definition` is recorded in the validation
history and reports. Old history without that definition is accepted only
for equal-area data, where the previous and current aggregation agree.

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
native-area render with only 2 sampling steps, preferring a non-square prompt
when available. Width and height come from that prompt. It checks training/resume/export/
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
adapters using identical prompts, seeds, per-prompt **width/height**, and
sampling settings. For each of the three styles, the suite contains
**24 cases: 8 held-out captions + 6 novel compositions × 2 seeds + 2 controls ×
2 seeds**. Portrait, landscape, and square outputs use the same area policy.
The two controls omit the requested style or ask for a photograph. The older
Disney suite has 16 square-image cases and should not be confused with this
new suite. Defaults are
50 sampling steps, CFG 4, timestep shift 3, SDPA, and no prompt enhancement.
`RENDER_STEPS` and `ATTN_BACKEND` change both sides of the comparison.

Each render has a JSON sidecar with model revision, adapter hash, image hash,
prompt/seed, and runtime settings. The summary rejects stale prompts/seeds,
mismatched settings, altered image hashes, a baseline containing an adapter,
or an adapted result without adapter provenance. It creates reference/base/LoRA
contact sheets and a JSON report. Pixel change measures whether the adapter
changed the output; dHash is only a coarse screen for copied training content.
**Neither is an automatic style score or proof of successful style transfer.**

Inspect all held-out and novel comparisons against the actual source style:
Dunhuang-inspired ornament, palette, and fabric flow; rounded 3D forms and
material/lighting treatment; or fine black ink contours, hatching, and paper
backgrounds. Also check requested subjects/objects/actions, anatomy, lettering,
and repetitive compositions. Compare both seeds of each novel/control prompt;
two seeds test those particular cases, not population-level reliability.
Controls reveal whether the adapter imposes a style beyond the requested
condition. A loss plateau must be interpreted together with these visual checks;
it does not by itself establish the desired image quality.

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

### Recorded results and verification status

On **2026-11-28 (Asia/Shanghai)**, one real Disney sticker training run
(`pt-xld3xucp`, output directory
`training/RUN/lora_style/u16_lora_2k_style_20261128_0332`) stopped normally at
step **650** under the earlier minimum-200 / every-50 / patience-5 / 1% rule.
Fixed held-out loss decreased from **0.05870819091796875** at step 0 to its
best value **0.04947662353515625** at step **400**, a **15.7245%** reduction.
The last value was 0.04999542236328125. There were no NaN/Inf skipped updates.
This is a validation-loss plateau on that split, not a proof of complete style
transfer. All 16 matched base/best/last cases were visually reviewed. The best adapter
shows the intended outlined, flat-color cartoon style on held-out and new
subjects. Fine attributes can weaken (for example, braids become straight hair),
and the no-style portrait also becomes cartoon. The last adapter preserves
the broad style but adds a noisy skin texture in one case and loses a requested
tattoo in another; step 400 remains the preferred checkpoint. See the run
directory visual-review JSON records for the case-level qualitative findings.

That run used the U1.6 revision pinned above, 41 training / 8 held-out square
images at 2048 × 2048, rank/alpha 32, LR `1e-4`, warmup 20, DP 8, and two fixed
validation noise repeats. Hardware was 8 NVIDIA H100 80 GB HBM3 GPUs with
driver 550.90.07. Training versions were torch 2.5.1+cu124, transformers 4.43.4,
and flash-attn 2.7.4.post1. Its recorded repository base was
`0ebbdf609d214c59b8ead5d8ac7fa63a213981cb` with working-tree changes; the exact
loaded source is preserved in `training_source_snapshot/` and checked against
`environment.json` source hashes under that run directory. The best native
adapter SHA256 is
`d45bff581e07591e771e15eebc9cb25700d6182b0be7cb597edb534cbcf35079`.
Initial image inspection used torch 2.8.0+cu128 / transformers 5.15.0, 50 steps,
CFG 4, timestep shift 3, SDPA, fixed paired seeds, and no prompt enhancement.
These are records of one experiment, not a memory or throughput requirement.

The separate non-square GPU preflight `pt-ev54heuv` **succeeded** on
2026-11-28 (Asia/Shanghai). On the same model revision, eight H100 GPUs, driver,
and training/inference versions above, it completed two real updates followed
by two resumed updates, processing 32 generation images. A mixed batch contained
seven 4056-token images and one 4096-token image, with one image per data rank.
All 588 LoRA tensors continued changing after optimizer/data-state restoration,
remained finite, and passed native/PEFT export checks. Two-step inference
produced both 1664 × 2496 and 2496 × 1664 PNGs using the exported adapter.
Those two-step renders verify dimensions and the execution path only; they
are not style-quality evidence. The preflight records source hashes, exact
settings, and results under
`training/RUN/lora_style/u16_lora_native_area_preflight_20261128_0408`.

### Three native-area style results, 2026-11-28

The three independent 1000-image runs used the native-area policy above,
repository commit `125deb8e072103dd6de3da81de611d42c98ec72c`, and the pinned
U1.6 weights. Each ran on eight H100 80 GB GPUs in PAI with verified `HIGHEST`
priority. Each stopped at **600 optimizer updates** under the declared
minimum-500 / every-100 / patience-5 / 1% held-out improvement rule, processing
4800 image-caption records. That is approximately 2.4 passes over the 2000
bilingual records, not 4800 unique training images. No NaN/Inf updates were
skipped. All best/last exports passed finite-tensor, checkpoint equivalence,
native/PEFT export, and sampled native-loader checks.

| Style | SCO job | Best step | Base held-out loss | Best held-out loss | Relative reduction |
| --- | --- | --- | --- | --- | --- |
| Dunhuang / apsara | `pt-bpmj0jb2` | 300 | 0.15038434 | 0.14836804 | 1.34% |
| Cute 3D | `pt-9qqwxi4u` | 600 | 0.08422876 | 0.08022873 | 4.75% |
| Pen line art | `pt-fj40a8az` | 600 | 0.29168721 | 0.28594992 | 1.97% |

These reductions measure fitting on the fixed holdouts, **not style quality**.
Training-batch loss fluctuated with images and noise; it did not decrease
monotonically. The stopping criterion is a measured validation plateau, not a
claim of a global optimum.

All 24 paired cases per style were visually reviewed against source examples.
Inference used 50 steps, CFG 4, timestep shift 3, SDPA, no prompt enhancement,
and matched seeds and native dimensions. There are **168 independently rendered
image files**: 72 for Dunhuang (base / best-300 / last-600), and 48 each for
3D and line art, whose best and last checkpoints are identical and reused.
The qualitative conclusion is **conditional style refinement with content
tradeoffs**. The base already produces all three broad styles from explicit
style prompts; loading these adapters is not an unconditional style switch.

- **Dunhuang:** stronger mineral-color decoration, cloud/ribbon contours, and
  flatter rendering in many cases. Source images also mix mural decoration with
  dimensional objects, so flatter or cleaner is not always closer to the source.
  Both seeds of the lotus-planet prompt lose the lotus-shaped celestial object.
  Step 600 has similar overall style and does not consistently improve on step
  300; retain step 300 as the validation-selected default.
- **Cute 3D:** rounder faces/eyes and more toy-like surfaces, with brighter colors.
  Content errors remain: an extra robot arm in one seed, a sunflower-shaped
  umbrella becoming an ordinary yellow umbrella, and a missing round bakery
  window in another case. This is not a universal improvement in fidelity.
- **Pen line art:** less heavy gray shading and clearer ink contours, paper
  backgrounds, and accent colors. Some scenes lose too much fur/glass texture;
  two selective-color cases place color outside the requested object. The source
  dataset itself contains accent colors and some colorful line drawings, which
  were retained. The four explicitly monochrome novel renders had no obvious
  color leakage, but this is not a general monochrome guarantee.

The two seeds per novel/control prompt retained the broad style direction in
this suite. They do not establish a population-level success rate. Neutral and
photographic controls largely retained their non-target appearance, so use
explicit style wording. Splits are disjoint by selected image, not by semantic
theme; no claim of completely unseen visual concepts is made.

Local evidence (generated artifacts are not committed to Git) is indexed in
[`results.html`](RUN/lora_style/u16_three_styles_1k_native_20261128/results.html).
The same suite directory contains `final_verification.json`, source snapshots,
job manifests, training curves, and the primary visual review. The index links
the full prompts in each prepared data directory. Individual run directories
contain `visual_review_independent.json`, render sidecars, all comparison sheets,
and `adapters/best/lora.safetensors` plus the PEFT export:

```text
training/RUN/lora_style/u16_dunhuang_apsara_1k_native_20261128_041525/
training/RUN/lora_style/u16_3d_cute_1k_native_20261128_041525/
training/RUN/lora_style/u16_bw_lineart_1k_native_20261128_041525/
```
