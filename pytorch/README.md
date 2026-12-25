# MUDDFormer — PyTorch Training & Inference (`pytorch/`)

This directory provides HuggingFace-compatible PyTorch implementations of **MUDDFormer** and **MUDDPythia**, together with:

1. **Fused Triton Training Engine & DDP Pretraining** (`training/engine.py`, `training/triton_ops.py`, `train_mudd.py`, `configs/`): wraps a live HuggingFace `MUDDFormer` without weight copies so DDP, AdamW, and `save_pretrained()` operate directly on standard HF weights. Includes contiguous-buffer fused Triton forward/backward kernels (`h_buf` / in-place `grad_h_buf`, zero $O(L^2)$ activation stacking, fused Q/K/V + PrePostDANorm RMSNorm, `1× bmm` multiway QKV projection), FlashAttention-2 causal SDPA, `torch.compile` (0 Dynamo graph breaks), optional `--grad-checkpoint`, sparse `MUDDFormer-k×p` (`--dense-dilation`, `--dense-period`, Paper Section 3.5), standalone YAML configs (`configs/muddformer_*.yml`), and FineWeb10B scripts.
2. **Accelerated Inference with `torch.compile`** (`muddformer/`, `muddpythia/`): static KV + Layer caches for fast prefill and autoregressive decode.

We release pretrained **[MUDDFormer-2.8B](https://huggingface.co/Caiyun-AI/MUDDFormer-2.8B)**, **[MUDDPythia-1.4B](https://huggingface.co/Caiyun-AI/MUDDPythia-1.4B)**, and **[MUDDPythia-2.8B](https://huggingface.co/Caiyun-AI/MUDDPythia-2.8B)** (pretrained on 300B Pile tokens) on HuggingFace 🤗. Please see the paper [MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections](https://arxiv.org/abs/2502.12170) for details.

---

## Installation

```bash
cd pytorch
pip install -r requirements.txt
```

*(Tested with Python 3.10, `torch >= 2.5`, `triton >= 3.1`, `transformers >= 4.40` on NVIDIA A800-80GB GPUs.)*

---

## Directory Overview

```text
pytorch/
├── configs/           # Standalone YAML training configs (`small`, `medium`, `large`, `xl`, `2p8b`, `large_deep`, `xl_deep`)
├── muddformer/        # Pure HF MUDDFormerConfig & MUDDFormer (PrePostDANorm, QK-Norm, sparse k×p, KV+Layer cache)
├── muddpythia/        # Pure HF MUDDPythiaConfig & MUDDPythia
├── training/          # Fused Triton MUDD chain & RMSNorm ops, training engine, presets & FineWeb10B loader
├── tests/             # Unit & integration tests (init, Triton fwd/bwd parity, torch.compile, k×p, inference alignment)
├── train_mudd.py      # Single-GPU / multi-GPU (`torchrun` DDP) training & alignment entrypoint
└── plot_curves.py     # Plot & compare train/val loss curves vs. tokens, steps, or wall-clock time
```

---

## 1. PyTorch Pretraining (MUDDFormer vs. Transformer++)

`train_mudd.py` trains **MUDDFormer** (`--mudd`) and matched **Transformer++** (`--no-mudd`) models on GPT-2 tokenized FineWeb10B binary shards from [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) ([`kjj0/fineweb10B-gpt2`](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2)).

**Data download:** Shards (~200 MB / 100M tokens each; `--num-train-shards 20` ≈ 4.2 GB including val) are downloaded automatically on rank 0 into `pytorch/data/fineweb10B` (override with `--data-dir`). On slow connections or large shard counts, pre-download ahead of `torchrun` (set `HF_ENDPOINT` if using a mirror) and pass `--skip-download`:

```bash
python -c "import sys; sys.path.insert(0, 'pytorch'); from training.data import download_fineweb10b_shards; download_fineweb10b_shards('pytorch/data/fineweb10B', num_train_shards=20)"
```

### Reproducing the Pretraining Experiments

Pass any YAML config via `--config` (any CLI flag overrides the YAML):

```bash
# Train MUDDFormer directly from YAML (replace `small` with `medium` / `large` / `xl` / `2p8b` / `large_deep` / `xl_deep`):
torchrun --standalone --nproc_per_node=8 pytorch/train_mudd.py \
  --config pytorch/configs/muddformer_small.yml

# Train matched Transformer++ baseline from the same YAML (`--no-mudd` also disables depth-scaled FFN):
torchrun --standalone --nproc_per_node=8 pytorch/train_mudd.py \
  --config pytorch/configs/muddformer_small.yml --no-mudd \
  --out-dir pytorch/runs/transformerpp_small_2b_seq4096_b128

# Optional: sparse MUDDFormer-k×p connectivity (Paper Section 3.5; default 1x1 = no dilation / full dense):
torchrun --standalone --nproc_per_node=8 pytorch/train_mudd.py \
  --config pytorch/configs/muddformer_small.yml --dense-dilation 2 --dense-period 2 \
  --out-dir pytorch/runs/muddformer_small_2x2_2b_seq4096_b128

# Optional: toggle PreDANorm / PostDANorm (`muddformer_small.yml` defaults to `prenorm=True, postnorm=False`, which adds an R-stream residual shortcut `y_res + DA_R`; `medium+` YAMLs default to `prenorm=True, postnorm=True`):
torchrun --standalone --nproc_per_node=8 pytorch/train_mudd.py \
  --config pytorch/configs/muddformer_medium.yml --mudd-prenorm --no-mudd-postnorm

# Plot comparison curves (by tokens, step, or wall-clock time):
python pytorch/plot_curves.py \
  --runs pytorch/runs/transformerpp_small_2b_seq4096_b128 \
         pytorch/runs/muddformer_small_2x2_2b_seq4096_b128 \
         pytorch/runs/muddformer_small_2b_seq4096_b128_lr1e3 \
  --labels "Transformer++-Small" "MUDDFormer-Small 2x2" "MUDDFormer-Small 1x1" \
  --x-axis tokens --out pytorch/runs/compare_small_2b.png
```

*(The default YAMLs target 8 GPUs and explicitly enforce `batch_size == micro_batch_size * world_size * grad_accum`. On a different GPU count—e.g. a single GPU—adjust `--grad-accum` or pass `--grad-accum 0` to auto-compute it.)*

After training completes, `--verify-inference` (enabled by default) converts the trained weights to BF16 and verifies end-to-end KL alignment across the Triton training engine (`build_train_model`), pure HuggingFace `MUDDFormer` forward, and cached prefill + autoregressive decode (`setup_caches`).

### 8×A800 Training Throughput & FineWeb 2B-Token Results

Measured on `8×A800-80GB` (`torchrun --nproc_per_node=8`, `524,288 tok/step` at maximum per-GPU `micro_batch_size` without OOM: `Small` `4096×128` `grad_accum=1`, `Medium–XL` `2048×256` `grad_accum=1`, `2.8B` `2048×256` `mbs=8, grad_accum=4`; `--compile`, `--grad-checkpoint`, BF16, PrePostDANorm enabled) with fused Triton MUDD kernels (`training/triton_ops.py`). Throughput and Peak Mem are reported relative to the matched Llama / Transformer++ baseline (`100%`):

| Model | Params | Connectivity (`k×p`) | Throughput (`vs. Llama`) | Peak Mem (`vs. Llama`) |
| --- | ---: | :---: | ---: | ---: |
| **MUDDFormer-Small** | 162.88M | `1×1` | **87.4%** | 108.2% |
| **MUDDFormer-Small** (`2×2`) | 162.54M | `2×2` | **94.6%** | 105.0% |
| **MUDDFormer-Medium** | 414.10M | `1×1` | **83.2%** | 116.1% |
| **MUDDFormer-Large** | 838.13M | `1×1` | **85.5%** | 121.2% |
| **MUDDFormer-XL** | 1.445B | `1×1` | **88.6%** | 123.2% |
| **MUDDFormer-2.8B** | 2.805B | `1×1` | **84.3%** | 109.1% |

*Tip — Sparse `MUDDFormer-k×p` connectivity:* Passing `--dense-dilation 2 --dense-period 2` (`2×2`, Paper Section 3.5) boosts `Small` throughput from **87.4% → 94.6%** (`105.0%` peak mem) while retaining most of the quality gain.

**FineWeb 2B-token validation (`Small`, `T=4096, B=128, lr=1e-3, init_std=0.02, no QK-Norm`, 10.49M full val):** With the default `mudd_prenorm=True, mudd_postnorm=False` (`muddformer_small.yml`) recipe, **MUDDFormer-Small (`1×1`)** achieves **3.2865** val loss / **26.75** PPL (**−0.1846** loss vs. Transformer++-Small **3.4711** / **32.17**; `KL = 2.84e-4` against pure HF forward and `3.09e-4` against cached prefill + decode). Sparse **`2×2`** (`--dense-dilation 2 --dense-period 2`) reaches **3.3087** val loss / **27.35** PPL (**−0.1624** vs. Transformer++, retaining **88.0%** of `1×1`'s gain; `KL = 2.58e-4` / `3.18e-4`) while matching **94.6%** of Transformer++ throughput:

![Transformer++-Small vs MUDDFormer-Small 2x2 vs MUDDFormer-Small 1x1 Training & Validation Loss on 2B FineWeb Tokens (T=4096, B=128)](../assets/pytorch_train_small_2b.png)

### Running Unit & Integration Tests

```bash
python -m unittest discover -s pytorch/tests -v
```

---

## 2. Generation (Pretrained HuggingFace Checkpoints)

```python
import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

os.environ["TOKENIZERS_PARALLELISM"] = "false"

device = torch.device("cuda:0")
dtype = torch.bfloat16
MAX_BATCH_SIZE = 1
MAX_SEQ_LENGTH = 2048
NUM_TOKENS_TO_GENERATE = 10
COMPILE = True

tokenizer = AutoTokenizer.from_pretrained("Caiyun-AI/MUDDFormer-2.8B")
model = AutoModelForCausalLM.from_pretrained("Caiyun-AI/MUDDFormer-2.8B", trust_remote_code=True)
model = model.to(device=device, dtype=dtype)
with torch.device(device):
    model.setup_caches(max_batch_size=MAX_BATCH_SIZE, max_seq_length=MAX_SEQ_LENGTH, dtype=dtype)

def decode_one_token(model, cur_token, input_pos):
    logits = model(cur_token, input_pos=input_pos, return_tensor=True)
    return torch.argmax(logits[:, -1], dim=-1)[:, None]

prompt = "Beijing is the capital of China. London is the capital of"
input_ids = tokenizer.encode(prompt, return_tensors="pt")
compiled_decode_one_token = torch.compile(decode_one_token, mode="reduce-overhead", fullgraph=True) if COMPILE else None

for i in range(10):
    t0 = time.time()
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids.to(device),
            num_tokens_to_generate=NUM_TOKENS_TO_GENERATE,
            compiled_decode_one_token=compiled_decode_one_token,
        )
        if i == 0:
            print(f"Generated text: {tokenizer.decode(generated_ids[0])}")
    print(f"Time consumed at iteration {i}: {time.time() - t0:.4f}s")
```
