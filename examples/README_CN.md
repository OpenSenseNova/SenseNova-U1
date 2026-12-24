# 示例

ComfyUI 用户可参阅 [SenseNova-U1.6 官方模板](comfyui/README.md)。

想先在本地扩写提示词，再生成图片，请直接查看 [PE → U1.6 分步指南](#用-sensenova-u16-pe-t2i-在本地扩写提示词)。

本目录提供 SenseNova-U1 的参考推理脚本。所有脚本均刻意保持自包含——除 `sensenova_u1` 包本身外，仅依赖 `torch`、`transformers`、`pillow`、`numpy`（以及可选的 `tqdm` / `flash-attn`）。

每个任务位于独立的子目录下，并配有对应的 `data/` 示例输入目录：

```
examples/
├── README.md
├── t2i/                       # 文生图
│   ├── inference.py
│   ├── pe.py                  # 本地提示词扩写
│   └── data/
│       ├── samples.jsonl
│       ├── samples_reasoning.jsonl
│       └── samples_infographic.jsonl
├── editing/                   # 图像编辑（it2i）
│   ├── inference.py
│   └── data/
│       ├── samples.jsonl
│       ├── samples_reasoning.jsonl
│       ├── images/
│       └── images_reasoning/
├── interleave/                # 图文交错生成（可直接运行）
│   ├── inference.py
│   ├── run.sh
│   └── data/
│       ├── samples.jsonl
│       ├── samples_reasoning.jsonl
│       ├── images/
│       └── images_reasoning/
└── vqa/                       # 视觉理解 / VQA
    ├── inference.py
    └── data/
        ├── samples.jsonl
        └── images/
```

## 单卡显存模式

U1.5 单卡推理先用 `--vram_mode balanced`；省略这个参数时，CLI 仍使用 `full`。四个参考脚本（t2i / interleave / editing / vqa）都支持下表模式。`balanced` / `low` 会占用较多系统内存：U1.5 的 RTX 5090 测试中，进程 CPU RSS 峰值约 52.2 GiB。可先按 64 GB 系统内存规划，具体测试范围和显存数据见[U1.5 显存与耗时实测](../docs/u1.5_inference_CN.md)。

| `--vram_mode` | 行为 |
|---------------|------|
| `full`        | 整模型常驻 GPU，不做 offload。（默认）|
| `fast`        | 异步预取，并在 GPU 显存预算内常驻 generation 层。|
| `low`         | 每层同步 CPU<->GPU 交换，降低权重显存占用。|
| `balanced`    | 异步预取，尽量让数据传输与计算重叠。U1.5 的推荐起始模式。|

四个脚本共用以下 `fast` 常驻参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--fast_vram_fraction` | `0.90` | 物理显存比例形式的自动预算。|
| `--fast_vram_headroom_gib` | `2` | 为后续分配保留的可复用显存余量。|
| `--fast_activation_reserve_gib` | `4` | decoder 后续激活预留。|
| `--fast_vram_budget_gib` | 未设置 | 覆盖 fraction 的绝对预算。|

```bash
python examples/t2i/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --prompt "A cinematic mountain village at sunrise" \
  --vram_mode balanced \
  --output output.png
```

## 文生图（Text-to-Image）

单条 prompt 推理：

```bash
python examples/t2i/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --prompt "一张四步手冲咖啡信息图，浅色背景，标题为「手冲咖啡」" \
  --bucket 4m --aspect_ratio 16:9 \
  --vram_mode balanced \
  --batch_size 1 \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --output output.png \
  --profile
```

旧版信息图的[原始提示词](t2i/data/u1_infographic_prompt.txt)保留作案例输入，其中的发布文案不代表当前版本。

通过 JSONL 文件批量推理时，每行须包含 `prompt`，也可指定 `seed`。同时提供 `width` 和 `height` 时，这组宽高会覆盖该样本的 CLI 输出尺寸。

```bash
python examples/t2i/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT \
    --jsonl examples/t2i/data/samples.jsonl \
    --output_dir outputs/ \
    --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
    --profile
```

可参考 [`t2i/data/samples.jsonl`](./t2i/data/samples.jsonl) 中的精简起步样例。完整参数列表请运行 `python examples/t2i/inference.py --help` 查看。

面向信息图（infographic）的批量生成示例：

```bash
python examples/t2i/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT-Infographic-V3 \
    --jsonl examples/t2i/data/samples_infographic_V2.jsonl \
    --output_dir outputs/ \
    --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
    --profile
```

可参考 [`t2i/data/samples_infographic_V2.jsonl`](./t2i/data/samples_infographic_V2.jsonl) 运行信息图展示 prompt。模型细节可见 [Infographic Model](../docs/u1_infographic_model_CN.md)。

信息图 8-step LoRA 批量生成（V1.0 LoRA）

```bash
hf download sensenova/SenseNova-U1-8B-MoT-LoRAs \
  SenseNova-U1-8B-MoT-Infographic-LoRA-8step-V1.0.safetensors \
  --local-dir ./models/SenseNova-U1-8B-MoT-LoRAs

python examples/t2i/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT-Infographic \
    --lora_path ./models/SenseNova-U1-8B-MoT-LoRAs/SenseNova-U1-8B-MoT-Infographic-LoRA-8step-V1.0.safetensors \
    --jsonl examples/t2i/data/samples_infographic.jsonl \
    --output_dir outputs/ \
    --cfg_scale 1.0 --cfg_norm none --timestep_shift 3.0 --num_steps 8 \
    --profile
```

上述 8-step 信息图 LoRA 面向 `SenseNova-U1-8B-MoT-Infographic` 发布，也可搭配 `SenseNova-U1-8B-MoT-Infographic-V2` 使用以获得更快生成速度，但可能带来美观度下降、文字模糊或重复等问题。追求最佳质量时，建议使用完整 V2 checkpoint。

### T2I 推理模式（think mode）

模型支持在扩散去噪前先进行一段**推理**：会先自回归生成 `<think>...</think>`，随后再生成图像。

单条 prompt（输出图像 + 推理文本）：

```bash
python examples/t2i/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --prompt "A male peacock trying to attract a female" \
  --bucket 4m --aspect_ratio 1:1 \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --seed 42 \
  --think \
  --print_think \
  --output outputs/peacock.png
```

该命令会写出 `outputs/peacock.think.txt`，也支持用 `--think_output /path/to/reasoning.txt` 指定保存路径，或用 `--print_think` 直接打印到标准输出。

```bash
python examples/t2i/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT \
    --jsonl examples/t2i/data/samples_reasoning.jsonl \
    --output_dir outputs/ \
    --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
    --seed 42 \
    --think \
    --print_think \
    --profile
```

JSONL 模式下，`--think` 设置本次运行的默认值。样本的 `think` 字段可以覆盖该默认值。

### 推荐分辨率档位

脚本会在每条样本生成前打印最终尺寸，例如 `[resolution] sample=1 --width 1536 --height 1536`。样本序号从 1 开始。要复现该输出尺寸，可直接复制这两个参数。两者均须为 32 的正整数倍，这组宽高优先于 `--bucket` 和 `--aspect_ratio`。

用 `--bucket` 指定总像素预算，用 `--aspect_ratio` 选择宽高比。CLI 接受 `1m` 到 `16m` 之间的值（含两端），也支持 `2.5m` 和 `12.5m` 等小数。每个 `m` 对应 1024 × 1024 像素，推荐从 `4m` 开始。宽高比用 `宽:高` 格式表示，宽和高均为正整数，比例范围为 `1:3` 到 `3:1`（含两端），例如 `21:9` 或 `5:4`。只传其中一个参数时，另一个取默认值 `4m` 或 `9:16`。脚本根据总像素预算和宽高比计算尺寸，再将宽和高向下对齐到 32 的倍数。请选用支持所需输出尺寸的模型权重。下表给出部分尺寸示例。

| 宽高比        | 1M 宽 × 高 | 4M 宽 × 高 | 16M 宽 × 高 |
| :----------- | :--------- | :--------- | :---------- |
| 1:1          | 1024 × 1024             | 2048 × 2048             | 4096 × 4096             |
| 16:9 / 9:16  | 1344 × 768 / 768 × 1344 | 2720 × 1536 / 1536 × 2720 | 5440 × 3072 / 3072 × 5440 |
| 3:2 / 2:3    | 1248 × 832 / 832 × 1248 | 2496 × 1664 / 1664 × 2496 | 4992 × 3328 / 3328 × 4992 |
| 4:3 / 3:4    | 1152 × 864 / 864 × 1152 | 2336 × 1760 / 1760 × 2336 | 4704 × 3520 / 3520 × 4704 |
| 2:1 / 1:2    | 1440 × 704 / 704 × 1440 | 2880 × 1440 / 1440 × 2880 | 5792 × 2880 / 2880 × 5792 |
| 3:1 / 1:3    | 1760 × 576 / 576 × 1760 | 3520 × 1152 / 1152 × 3520 | 7072 × 2336 / 2336 × 7072 |

文生图默认使用 `4m` 和 `9:16`（1536 × 2720）。例如，`--bucket 8m --aspect_ratio 1:1` 会选中 2880 × 2880。批量推理时，这组参数为未指定宽高的样本设置输出尺寸。

### 用 SenseNova-U1.6-PE-T2I 在本地扩写提示词

按[安装指南](../docs/installation_CN.md)配置环境，以下命令从**仓库根目录**运行。PE 和 T2I 共用同一环境。

`--enhance` 默认使用 SenseNova-U1.6-PE-T2I 在本地扩写。如果环境变量 `U1_ENHANCE_BACKEND` 已设为外部 API，使用 `--enhance sensenova/SenseNova-U1.6-PE-T2I` 可确保提示词留在本地。首次使用会从 Hugging Face 下载模型。PE 释放后才加载 U1.6。JSONL 批量输入也只加载一次 PE。

本地流程使用 BF16 PE 和 BF16 U1.6 权重。PE 解码参数在 Transformers 有直接对应项的范围内与实测 ComfyUI 设置保持一致：关闭 thinking、开启采样、temperature `1.0`、top-k `20`、top-p `0.95`、seed `42`，最多生成 `4096` 个新 token。ComfyUI 的 presence penalty 在 `transformers.generate()` 中没有直接等价项，因此本地流程不应用该参数。

```bash
python examples/t2i/inference.py \
  --model_path sensenova/SenseNova-U1.6-8B-MoT \
  --prompt "A girl with closed eyes, flowers drifting in front of her face" \
  --enhance --print_enhance \
  --width 2048 --height 2048 --seed 42 \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --vram_mode full --attn_backend sdpa \
  --output outputs/u16_pe/image.png
```

已有权重时，将目录传给 `--model_path`，并使用 `--enhance models/SenseNova-U1.6-PE-T2I`。`--print_enhance` 会打印原始和扩写后的提示词。示例使用 `full` 显存常驻模式，其他选项见[单卡显存模式](#单卡显存模式)。

单独运行 PE：

```bash
python examples/t2i/pe.py \
  --prompt "A girl with closed eyes, flowers drifting in front of her face" \
  > enhanced_prompt.txt
```

可用 `--model_path` 指定本地 PE 目录。独立 CLI 还提供 `--max_new_tokens`、`--seed`、`--temperature`、`--top_k` 和 `--top_p`，默认值与上述实测设置一致。手动分两步运行时，将保存的文本传给图像脚本的 `--prompt`，省略 `--enhance`。

### 信息图场景的 Prompt 增强

外部 API 仍可选用。设置 `U1_ENHANCE_BACKEND=chat_completions` 或 `anthropic`，并按[提示词增强说明](../docs/prompt_enhancement_CN.md)配置 API 凭证。

## 图像编辑（it2i）

单次编辑：

```bash
python examples/editing/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --prompt "Change the jacket of the person on the left to bright yellow." \
  --image examples/editing/data/images/1.webp \
  --bucket 4m --aspect_ratio 1:1 \
  --cfg_scale 4.0 --img_cfg_scale 1.0 --cfg_norm none \
  --timestep_shift 3.0 --num_steps 50 \
  --output edited.png \
  --profile --compare
```

通过 JSONL 文件批量编辑时，每行须包含 `prompt` 和 `image`，后者可以是单条参考图路径或路径列表。可选的 `type` 用于输出文件名。整次运行的种子通过 `--seed` 设置。

```bash
python examples/editing/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT \
    --jsonl examples/editing/data/samples.jsonl \
    --output_dir outputs/editing/ \
    --cfg_scale 4.0 --img_cfg_scale 1.0 --cfg_norm none \
    --timestep_shift 3.0 --num_steps 50 \
    --profile --compare
```

### 信息图编辑

使用 `SenseNova-U1-8B-MoT-Infographic-V3` 进行信息图编辑：

```bash
python examples/editing/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT-Infographic-V3 \
  --prompt "将信息图的主标题修改为‘SenseNova-U1 V3’，保持其他内容和布局不变。" \
  --image docs/assets/showcases/t2i_infographic/0004.webp \
  --cfg_scale 4.0 --img_cfg_scale 1.0 --cfg_norm none \
  --timestep_shift 3.0 --num_steps 50 \
  --output edited_infographic.png \
  --profile --compare
```

图像编辑可指定确切尺寸、使用预算和比例计算，或根据输入图自动推导。

- 同时传入 `--width` 和 `--height` 可复用确切的输出尺寸。
- 传入 `--bucket 4m --aspect_ratio 1:1` 选择 2048 × 2048，或从[分辨率表](#推荐分辨率档位)选择其他组合。
- 自动推导时，`smart_resize` 使用第一张输入图经过输入缩放后的宽高比。输出面积以 `--target_pixels`（默认 `2048 * 2048`）为目标，宽和高对齐到 32 的倍数。

JSONL 中的样本可以同时指定 `width` 和 `height` 来覆盖 CLI 选定的尺寸，二者均须为 32 的倍数。

为了获得更好的编辑质量，建议尽量提供高分辨率输入/参考图。
显存有限时可使用 `--input_max_pixels auto`：1-2 张图保持单图最高2048 × 2048，超过 2 张时把两张 2048 × 2048 的总预算均分给所有输入图。
这个策略是基于“两张 2048 × 2048 参考图”的显存预算给出的保守默认值；
可根据自己的显卡显存和编辑效果调节，也可传入整数，例如 `1048576` 表示单张输入图最高约 1024 × 1024。
外层 resize-to-budget 默认开启；可传 `--no-do-resize` 跳过这一步，但模型原生图像预处理仍会应用自己的输入尺寸限制。
脚本会在生成前打印每张输入图的上限。

CFG 默认值：`--cfg_scale 4.0`（文本引导强度），`--img_cfg_scale 1.0`（默认关闭图像 CFG）。完整参数列表请运行 `python examples/editing/inference.py --help` 查看。

可参考 [`editing/data/samples.jsonl`](./editing/data/samples.jsonl) 中的精简起步样例。


## 图文交错生成（Interleave）

`examples/interleave/inference.py` 调用的是 `model.interleave_gen`，可在**单次响应中交错生成文本与图像**。模型可以在 `<think>...</think>` 推理块中生成中间图像，再给出简洁的答复。将 `MODEL_PATH` 设为本地权重路径或 Hugging Face 模型 ID，再运行 `bash examples/interleave/run.sh` 即可启动下面的示例。参见 [`interleave/run.sh`](./interleave/run.sh)。

每个样本将提示词和生成文本写入 `<stem>.txt`，将生成图像保存为 `<stem>_image_<i>.png`。有输入图像时也会保存 `<stem>_input_<i>.png`。JSONL 模式还会写出 `results.jsonl` 清单。

用 `--max_images 1` 可将单次生成限制为最多一张图（默认上限为 10 张），便于比较单图推理耗时。提示词仍有可能只返回文本而不出图。

可用 `--width` 和 `--height` 指定输出尺寸，也可用 `--bucket` 和 `--aspect_ratio` 计算。省略 CLI 尺寸参数时，带图样本按第一张输入图的宽高比计算尺寸，自动缩放的面积范围为 262,144 到 2,097,152 像素，宽高对齐到 32 的倍数。纯文本样本默认使用 `4m` 和 `9:16`（1536 × 2720）。

### 1) 单样本，仅文本 prompt
```bash
python examples/interleave/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --prompt "I want to learn how to cook tomato and egg stir-fry. Please give me a beginner-friendly illustrated tutorial." \
  --bucket 4m --aspect_ratio 16:9 \
  --output_dir outputs/interleave/text \
  --stem demo_text
```

### 2) 单样本，文本 prompt + 输入图像

```bash
python examples/interleave/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --prompt "<image>\n图文交错生成小猫游览故宫的场景" \
  --image examples/interleave/data/images/image0.jpg \
  --output_dir outputs/interleave/text_image \
  --stem demo_text_image
```

### 3) 通过 JSONL 批量推理

每行代表一个样本。对于纯文本样本，或通过 CLI 选择了输出尺寸的带图样本，同一行里的 `width` 和 `height` 可以覆盖默认或 CLI 选定的尺寸。整次运行的种子通过 `--seed` 设置。

```json
{"prompt": "..."}
{"prompt": "...", "image": ["a.jpg"]}
```

```bash
python examples/interleave/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT \
    --jsonl examples/interleave/data/samples.jsonl \
    --bucket 4m --aspect_ratio 16:9 \
    --output_dir outputs/interleave/jsonl
```

[`interleave/data/samples.jsonl`](./interleave/data/samples.jsonl) 同时包含纯文本和带图样本。

## 视觉理解（VQA）

单图问答，启用采样：

```bash
python examples/vqa/inference.py \
  --model_path sensenova/SenseNova-U1-8B-MoT \
  --image examples/vqa/data/images/menu.jpg \
  --question "My friend and I are dining together tonight. Looking at this menu, can you recommend a good combination of dishes for 2 people? We want a balanced meal — a mix of mains and maybe a starter or dessert. Budget-conscious but want to try the highlights." \
  --output outputs/menu_answer.txt \
  --max_new_tokens 8192 \
  --do_sample \
  --temperature 0.6 \
  --top_p 0.95 \
  --top_k 20 \
  --repetition_penalty 1.05 \
  --profile
```

如果省略 `--do_sample`（连同相关的采样参数），则切换为确定性的贪婪解码。

通过 JSONL 文件批量问答（每行必须包含 `image` 与 `question` 字段；`id` 为可选）：

```bash
python examples/vqa/inference.py \
    --model_path sensenova/SenseNova-U1-8B-MoT \
    --jsonl examples/vqa/data/samples.jsonl \
    --output_dir outputs/vqa/ \
    --max_new_tokens 8192 \
    --do_sample \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --repetition_penalty 1.05 \
    --profile
```

结果会写入 `outputs/vqa/answers.jsonl`，每行一个 JSON 对象，包含 `id`、`image`、`question` 和 `answer` 字段。

起步样例可参考 [`vqa/data/samples.jsonl`](./vqa/data/samples.jsonl)。

### 生成参数

| Flag | Default | 说明 |
| :--- | :------ | :---------- |
| `--max_new_tokens` | 1024 | 生成响应的最大长度 |
| `--do_sample` | off (greedy) | 启用采样 |
| `--temperature` | 0.7 | 采样温度（需配合 `--do_sample` 使用） |
| `--top_p` | 0.9 | 核采样（Nucleus）阈值（需配合 `--do_sample` 使用） |
| `--top_k` | None | Top-k 采样（需配合 `--do_sample` 使用） |
| `--repetition_penalty` | None | 重复惩罚系数 |

完整参数列表请运行 `python examples/vqa/inference.py --help` 查看。
