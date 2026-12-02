# Run SenseNova-U1.6 on AMD ROCm

English | [简体中文](installation_rocm_CN.md)

This recipe runs U1.6 text-to-image with the Q4_0 GGUF checkpoint on Linux. The reference configuration uses one AMD Radeon AI PRO R9700 (gfx1201), ROCm 10.1.0, Python 3.12 and the ROCm build of PyTorch 2.14.0. Set up the Linux host driver and Docker before starting. [AMD Docker host prerequisites](https://rocm.docs.amd.com/en/docs-10.1.0/install/docker-containers.html#prerequisites) · [ROCm GPU compatibility](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html) · [AMD PyTorch container guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.1.0#get-started)

## Start the AMD PyTorch container

```bash
git clone --depth 1 https://github.com/OpenSenseNova/SenseNova-U1.git
cd SenseNova-U1

docker pull rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --mount type=bind,source="$PWD",target=/workspace --workdir /workspace \
  rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
```

## Install inference dependencies and check the GPU

Run the following commands inside the container. The virtual environment uses the ROCm PyTorch and torchvision packages already supplied by the image. Run the remaining commands in the same shell.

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

PyTorch exposes HIP devices as `cuda` devices. If either check fails, verify that the installed PyTorch build has HIP support and that the container can access `/dev/kfd` and the GPU's render device. [PyTorch HIP semantics](https://docs.pytorch.org/docs/2.14/notes/hip.html) · [GPU detection troubleshooting](https://github.com/OpenSenseNova/SenseNova-U1/issues/281)

## Download the Q4_0 model

The checkpoint takes 12.28 GB of disk space. Keep the downloaded configuration and tokenizer files in the same directory. [U1.6 GGUF model card](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)

```bash
MODEL_DIR=./models/SenseNova-U1.6-8B-MoT-GGUF
MODEL_FILE=SenseNova-U1.6-8B-MoT-Q4_0.gguf

hf download sensenova/SenseNova-U1.6-8B-MoT-GGUF \
  "$MODEL_FILE" config.json tokenizer_config.json vocab.json merges.txt \
  special_tokens_map.json added_tokens.json LICENSE \
  --revision 2427072366e0ea0688caac703727e02022641ac3 \
  --local-dir "$MODEL_DIR"
```

## Generate a test image

This command uses BF16 compute, PyTorch SDPA and the `balanced` memory mode. It writes a 512 × 512 image to `outputs/u16-rocm.png` after 20 steps. The profile reports model load time, generation time and PyTorch memory usage for the run.

```bash
mkdir -p outputs

PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python examples/t2i/inference.py \
  --model_path "$MODEL_DIR/$MODEL_FILE" --model_format gguf \
  --prompt "A product photograph of a single red ceramic mug on a wooden table, natural window light, plain background." \
  --width 512 --height 512 --num_steps 20 --seed 42 \
  --device cuda:0 --dtype bfloat16 --attn_backend sdpa --vram_mode balanced \
  --profile --output outputs/u16-rocm.png
```

For attention errors on other ROCm and PyTorch combinations, compare your environment with the versions in the upstream report. [ROCm SDPA issue](https://github.com/OpenSenseNova/SenseNova-U1/issues/261)
