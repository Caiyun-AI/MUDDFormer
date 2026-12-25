# MUDDFormer

This repository contains the code in both PyTorch and Jax for our paper.

> [**MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections**](https://arxiv.org/abs/2502.12170)\
> Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan

![MUDDFormer](assets/MUDDFormer_arch.jpg "MUDDFormer")

## Updates

- **[2026-12-25]** Added R-stream residual shortcut (`y_res + DA_R(...)`, zero-init bias on R) when `mudd_prenorm=True, mudd_postnorm=False`, and updated default Pre/Post-DANorm settings in the PyTorch training configs.
- **[2026-12-14]** Added PyTorch multi-GPU DDP pretraining with fused Triton MUDD kernels, standalone YAML configs, and sparse `MUDDFormer-k×p` support. See [`pytorch/README.md`](pytorch/README.md) for details.
- **[2025-02-12]** Initial release: Jax training code (MaxText), PyTorch inference code, and pretrained Hugging Face checkpoints (`MUDDFormer-2.8B`, `MUDDPythia-1.4B/2.8B`).

## About

We propose <strong>MU</strong>ltiway <strong>D</strong>ynamic <strong>D</strong>ense (<strong>MUDD</strong>) connections, a simple yet effective method to address the limitations of residual connections and enhance cross-layer information flow in Transformers. Unlike existing dense connection approaches with static and shared connection weights, MUDD generates connection weights dynamically depending on hidden states at each sequence position and for each decoupled input stream (the query, key, value or residual) of a Transformer block. MUDD connections can be seamlessly integrated into any Transformer architecture to create MUDDFormer. Extensive experiments show that MUDDFormer significantly outperforms Transformers across various model architectures and scales in language modeling, achieving performance of Transformers trained with 1.8x--2.4x compute. Notably, MUDDPythia-2.8B matches Pythia-6.9B in pretraining ppl and downstream tasks and even rivals Pythia-12B in five-shot settings, while adding only 0.23% parameters and 0.4% computation.

We open-source both Jax (TPU/GPU training) and PyTorch (multi-GPU training and inference) implementations in two separate folders.

## Jax 

- The source code is in the `jax/` folder, supporting train MUDDFormer on TPU or GPU with [google/MaxText](https://github.com/google/maxtext).
- Please refer to `jax/README.md` for details.

## PyTorch

- The source code is in the `pytorch/` folder, supporting multi-GPU DDP pretraining with fused Triton kernels (`torch.compile` + FineWeb10B configs for `small` / `medium` / `large` / `xl` / `2.8b` / DeepNarrow and sparse `k×p`) as well as accelerated inference with *torch.compile*.
- We also uploaded pretrained [MUDDFormer-2.8B](https://huggingface.co/Caiyun-AI/MUDDFormer-2.8B), [MUDDPythia-1.4B](https://huggingface.co/Caiyun-AI/MUDDPythia-1.4B) and [MUDDPythia-2.8B](https://huggingface.co/Caiyun-AI/MUDDPythia-2.8B) to Huggingface🤗. 
- Please refer to `pytorch/README.md` for details.
