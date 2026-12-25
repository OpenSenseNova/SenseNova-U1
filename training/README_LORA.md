# Text-to-image LoRA

Set up the [training environment](README.md#requirements) with Flash Attention.
Use a local 8B MoT checkpoint with its tokenizer. Put a short UTF-8 caption
beside each image, for example `cat.jpg` and `cat.txt`. Describe the subject
and action. Reserve a few prompts for comparison.

## Train

From `training/`, run

```bash
export MODEL=/path/to/SenseNova-U1.6-8B-MoT
bash shell/train_u1/8B_lora.sh "$MODEL" /path/to/captioned_images
```

The launcher indexes the images in place, trains the generation attention
and dense FFN adapters, and exports `RUN/u1_lora/100/lora.safetensors`.
It keeps the base frozen and preserves aspect ratios at about 2048² pixels
with 32-pixel alignment. Defaults are rank/alpha 32/32 and learning rate 1e-4.

### Training budget

For 50 images, start with the default 100 steps on 8 GPUs. That covers
800 samples, about 16 epochs. Compare held-out prompts at the same seed
before adding more steps.

For **one GPU**, use this command to keep the same effective batch size.

```bash
NPROC_PER_NODE=1 grad_accm=8 bash shell/train_u1/8B_lora.sh "$MODEL" /path/to/captioned_images
```

In [short U1.6-MoT runs](https://github.com/OpenSenseNova/SenseNova-U1/pull/325)
on one H100 80 GB at 2K, peak observed memory was **51.0 GiB** with
`grad_accm=8` and **49.6 GiB** with `grad_accm=1`. Allow extra headroom.
Each GPU processes one image per microbatch. On one node, estimate epochs as
`total_steps × NPROC_PER_NODE × grad_accm / image_count`.

Monitor `image_gen_loss`. Set `trigger_word` to prefix the captions.
Use a fresh `JOB_NAME` for each run. If you change the name or step count,
use `RUN/<JOB_NAME>/<total_steps>/` in the commands below.

## Compare with the base model

From the repository root, use the [inference environment](../docs/installation.md)
and the same base checkpoint.

```bash
.venv/bin/python examples/t2i/inference.py --model_path "$MODEL" \
    --lora_path training/RUN/u1_lora/100/lora.safetensors \
    --prompt "A red panda looking through a telescope" --seed 42 --output panda.png
```

Compare against the same prompt and seed with `--lora_path` omitted and
another output filename. For PEFT, run this from `training/`.

```bash
.venv/bin/python tools/export_lora_to_hf.py --src RUN/u1_lora/100/lora_state.pt \
    --tgt RUN/u1_lora/100 --format peft --base_model_name_or_path "$MODEL"
```
