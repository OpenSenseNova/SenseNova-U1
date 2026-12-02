# 在 AMD ROCm 上运行 SenseNova-U1.6

[English](installation_rocm.md) | 简体中文

本指南在 Linux 上使用 Q4_0 GGUF 权重运行 U1.6 文生图。参考配置为单张 AMD Radeon AI PRO R9700（gfx1201）、ROCm 10.1.0、Python 3.12 和 ROCm 版 PyTorch 2.14.0。开始前请安装 Linux 主机驱动和 Docker。 [AMD Docker 主机要求](https://rocm.docs.amd.com/en/docs-10.1.0/install/docker-containers.html#prerequisites) · [ROCm GPU 兼容信息](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html) · [AMD PyTorch 容器指南](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.1.0#get-started)

## 启动 AMD PyTorch 容器

```bash
git clone --depth 1 https://github.com/OpenSenseNova/SenseNova-U1.git
cd SenseNova-U1

docker pull rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --mount type=bind,source="$PWD",target=/workspace --workdir /workspace \
  rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
```

## 安装推理依赖并检查 GPU

在容器内执行以下命令。虚拟环境使用镜像自带的 ROCm 版 PyTorch 和 torchvision。后续命令都在同一个 Shell 中运行。

```bash
python3 -m venv --system-site-packages --without-pip /tmp/sensenova-rocm
source /tmp/sensenova-rocm/bin/activate

python -m pip install \
  'torch==2.14.0+rocm10.1.0' 'torchvision==0.29.0a0+rocm10.1.0' \
  'transformers==5.16.1' 'accelerate==1.14.0' 'diffusers==0.37.1' \
  'gguf==0.19.0' 'huggingface-hub==1.27.0' 'safetensors==0.8.0' \
  'sentencepiece==0.2.1' 'httpx==0.28.1'
```

```bash
python - <<'PYCODE'
import torch

assert torch.version.hip is not None, "Install the ROCm build of PyTorch"
assert torch.cuda.is_available(), "Check that the container can access the AMD GPU"
x = torch.ones((16, 16), device="cuda:0", dtype=torch.bfloat16)
torch.testing.assert_close(x @ x, torch.full_like(x, 16))
print(f"PyTorch {torch.__version__}, HIP {torch.version.hip}, {torch.cuda.get_device_name(0)}")
PYCODE
```

PyTorch 的 HIP 后端使用 `cuda` 设备名。若检查失败，请确认 PyTorch 构建包含 HIP 支持，并确认容器可访问 `/dev/kfd` 和 GPU 的渲染设备。 [PyTorch HIP 说明](https://docs.pytorch.org/docs/2.14/notes/hip.html) · [GPU 检测排查](https://github.com/OpenSenseNova/SenseNova-U1/issues/281)

## 下载 Q4_0 模型

主权重占用 12.28 GB 磁盘空间。请将配套配置和 tokenizer 文件与权重放在同一目录。 [U1.6 GGUF 模型卡](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)

```bash
MODEL_DIR=./models/SenseNova-U1.6-8B-MoT-GGUF
MODEL_FILE=SenseNova-U1.6-8B-MoT-Q4_0.gguf

hf download sensenova/SenseNova-U1.6-8B-MoT-GGUF \
  "$MODEL_FILE" config.json tokenizer_config.json vocab.json merges.txt \
  special_tokens_map.json added_tokens.json LICENSE \
  --revision 2427072366e0ea0688caac703727e02022641ac3 \
  --local-dir "$MODEL_DIR"
```

## 生成测试图片

以下命令使用 BF16 计算、PyTorch SDPA 和 `balanced` 显存模式。经过 20 步后，将 512 × 512 PNG 写入 `outputs/u16-rocm.png`。日志会报告本次模型加载时间、生成时间和 PyTorch 显存用量。

```bash
mkdir -p outputs

PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python examples/t2i/inference.py \
  --model_path "$MODEL_DIR/$MODEL_FILE" --model_format gguf \
  --prompt "A product photograph of a single red ceramic mug on a wooden table, natural window light, plain background." \
  --width 512 --height 512 --num_steps 20 --seed 42 \
  --device cuda:0 --dtype bfloat16 --attn_backend sdpa --vram_mode balanced \
  --profile --output outputs/u16-rocm.png
```

其他 ROCm 和 PyTorch 组合如果出现 attention 错误，可以对照上游报告中的环境版本。 [ROCm SDPA 问题](https://github.com/OpenSenseNova/SenseNova-U1/issues/261)
