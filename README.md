# GameAsset-Tex-4B

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-GameAsset--Tex--4B-ffd21e?style=for-the-badge)](https://huggingface.co/GameAsset-dev/GameAsset-Tex-4B)
[![Live ZeroGPU Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-ZeroGPU%20Space-0f766e?style=for-the-badge)](https://huggingface.co/spaces/NanoMathias/GameAsset-Tex-4B)
[![Interactive 3D Viewer](https://img.shields.io/badge/%F0%9F%A7%8A%203D%20Showcase-Interactive%20Viewer-2563eb?style=for-the-badge)](https://huggingface.co/spaces/GameAsset-dev/GameAsset-Tex-4B-Viewer)
[![License: Apache 2.0 / MIT](https://img.shields.io/badge/License-Apache%202.0%20%2F%20MIT-16a34a?style=for-the-badge)](NOTICE)
[![GameAsset.dev](https://img.shields.io/badge/Hosted%20Pipeline-GameAsset.dev-4f46e5?style=for-the-badge)](https://www.gameasset.dev)

Apache-2.0 2K 3D mesh texturing weights, drop-in ComfyUI custom node and workflow, optional FP8/SageSLA Triton kernels, and DDP training scripts built on [`FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and CC0-1.0 [`G-buffer-TexVerse`](https://huggingface.co/datasets/YiboZhang2001/G-buffer-TexVerse).

Runs locally in standard ComfyUI on **any 12+ GB NVIDIA GPU (RTX 30, 40, and 50 series)**. No Blackwell GPU or custom kernels required.

Developed by [GameAsset.dev](https://www.gameasset.dev) (Studie-Tech ApS). We use this and similar models to create 3D game assets for our game [TheNinja-RPG](https://www.theninja-rpg.com).

- **Try it now (free ZeroGPU Space):** https://huggingface.co/spaces/NanoMathias/GameAsset-Tex-4B
- **Interactive 3D viewer (360-degree GLB showcase + 9B vs. 4B comparison):** https://huggingface.co/spaces/GameAsset-dev/GameAsset-Tex-4B-Viewer
- **Model weights (Apache-2.0):** https://huggingface.co/GameAsset-dev/GameAsset-Tex-4B

![Input Reference vs Official UltraTex 9B vs GameAsset-Tex-4B on six original game assets](assets/showcase_grid.jpg)

*Identical 45k-triangle base meshes, seed `42`, `1536px` multi-view generation -> `2048x2048` `sharp_anchor_v2` bake, rendered under identical sRGB lighting. Bottom-right badges show NVIDIA GB10 view-generation time.*

## Quickstart (ComfyUI, RTX 30 / 40 / 50 series)

This repository is a drop-in ComfyUI custom node pack. You do not need to edit any Python files or download `Qwen3-4B`.

### 1. Install custom nodes

Clone into `ComfyUI/custom_nodes/` alongside [`UltraTex-ComfyUI-nodes`](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/studie-tech/GameAsset-Tex-4B
```

Restart ComfyUI. The pack automatically enables `FLUX.2-klein-base-4B` (`hidden_size=3072`) in `ComfyUI-UltraTex`, accepts both PEFT and ComfyUI LoRA files, and registers `GameAssetTex4BEmptyConditioning`.

### 2. Download models

Place the Apache-2.0 base models in ComfyUI:
- `flux-2-klein-base-4b.safetensors` -> `ComfyUI/models/diffusion_models/`
- `flux2-vae.safetensors` -> `ComfyUI/models/vae/`

Place the GameAsset-Tex-4B weights from [GameAsset-dev/GameAsset-Tex-4B on Hugging Face](https://huggingface.co/GameAsset-dev/GameAsset-Tex-4B):
- `gameasset_tex_4b_lora_comfy.safetensors` (or `adapter_model.safetensors`) -> `ComfyUI/models/loras/`
- `gameasset_tex_4b_decoder.pt` (1536px CC0 foreground VAE decoder) -> `ComfyUI/models/ultratex/`
- `empty_pos_4b.pt` (precomputed empty `Qwen3-4B` conditioning, saves ~8 GB VRAM) -> `ComfyUI/models/ultratex/`

### 3. Drag and drop the workflow

Open [`comfyui/gameasset_tex_4b_workflow.json`](comfyui/gameasset_tex_4b_workflow.json) in ComfyUI, point `UTXLoadMeshV2` to your `.glb`/`.obj`/`.fbx` mesh, load a transparent PNG in `LoadImage`, and run.

### GPU and VRAM guide

Measured in stock ComfyUI (`1536px`, 10 views -> `2048x2048` `sharp_anchor_v2` bake, `empty_pos_4b.pt`):
- `fp8_e4m3fn` peaks at **8.29 GB VRAM** (use on 12 GB GPUs).
- `default` (BF16) peaks at **11.90 GB VRAM** and runs 20 to 40% faster in stock ComfyUI (use on 16+ GB GPUs).

| GPU class | Recommended ComfyUI `UNETLoader` dtype | Settings | Notes |
| --- | --- | --- | --- |
| 12 GB (RTX 3060, 4070, 5070) | `fp8_e4m3fn` | `empty_pos_4b.pt` + `tiled_decode=true` | 8.29 GB peak VRAM; skips Qwen3-4B (~8 GB saved) |
| 16 - 24+ GB (RTX 3090, A6000, 4080, 4090, 5080, 5090, A100) | `default` (BF16) | `empty_pos_4b.pt`, `view_res=1536`, `atlas=2048` | 11.90 GB peak VRAM; faster than `fp8_e4m3fn` in stock ComfyUI |
| Custom servers (SM89+ Ada / Hopper / Blackwell) | Optional Triton FP8-TW kernels | `kernels/blackwell_fp8_sagesla.py` | Native FP8 Tensor Core `torch._scaled_mm` (`3.68 GB` DiT cache) |

If you prefer loading `Qwen3-4B` via `CLIPLoader` instead of `empty_pos_4b.pt`, insert the included `GameAssetTex4BCompatPatch` node between `UNETLoader` and `UTXGenerateTextureViewsV23`.

## Cross-GPU benchmarks (standard ComfyUI + optional kernels)

Measured on the exact same `Crimson Kitsune Shinobi` 45k-triangle mesh (`seed=42`, `1536px` 10 views -> `2048x2048` `sharp_anchor_v2` UV bake, `empty_pos_4b.pt`, fresh clone of this repository):

| GPU | Architecture | Runtime | View Gen | 2K Bake | Total | Peak VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| NVIDIA RTX A6000 | Ampere (SM 8.6) | Stock ComfyUI (BF16) | 86.2 s | 16.1 s | 102.3 s | 11.90 GB |
| NVIDIA RTX A6000 | Ampere (SM 8.6) | Stock ComfyUI (`fp8_e4m3fn`) | 122.9 s | 18.2 s | 141.1 s | 8.29 GB |
| NVIDIA RTX 6000 Ada | Ada (SM 8.9) | Stock ComfyUI (BF16) | 71.1 s | 7.7 s | 78.7 s | 11.90 GB |
| NVIDIA RTX 6000 Ada | Ada (SM 8.9) | Stock ComfyUI (`fp8_e4m3fn`) | 85.4 s | 8.8 s | 94.2 s | 8.29 GB |
| NVIDIA A100-SXM4-80GB | Ampere (SM 8.0) | Stock ComfyUI (BF16) | 44.8 s | 5.8 s | 50.6 s | 11.90 GB |
| NVIDIA A100-SXM4-80GB | Ampere (SM 8.0) | Stock ComfyUI (`fp8_e4m3fn`) | 63.1 s | 6.7 s | 69.8 s | 8.29 GB |
| NVIDIA GB10 (DGX Spark) | Blackwell (SM 12.1) | Optional Triton FP8-TW + SageSLA | 39.9 s | 4.4 s | 44.3 s | ~13.8 GB (full pipeline) |

## Why this exists

Most existing UltraTex / FLUX.2 3D texturing checkpoints are trained on `FLUX.2-klein-base-9B`, which uses a non-commercial license. That blocks commercial games and indie tools from using the weights without a separate license agreement.

GameAsset-Tex-4B is trained from scratch on permissive components only:
- Base diffusion transformer: `black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0)
- Text conditioning: `Qwen/Qwen3-4B` (Apache-2.0, precomputed into `empty_pos_4b.pt`)
- Foreground VAE decoder: initialized from Apache-2.0 `flux2-vae` and fine-tuned on CC0 data
- Training dataset: all 32 shards (`43,869` objects) of `YiboZhang2001/G-buffer-TexVerse` (CC0-1.0)
- Multi-view baking pipeline: `UltraTex` (`sharp_anchor_v2`, MIT)

No 9B weights, 9B distillation, or non-commercial checkpoints were used.

## 9B vs. 4B comparison summary (NVIDIA GB10)

Native `1536px` multi-view generation (10 views) baked into a `2048x2048` UV atlas, compared against an optimized 9B NVFP4 baseline on the same 8-asset benchmark:

| Metric | 9B NVFP4 baseline | GameAsset-Tex-4B (FP8) |
| --- | ---: | ---: |
| License | Non-commercial | Apache-2.0 |
| DiT weight cache | 4.91 GB | 3.68 GB |
| Complex character (armored character) view gen | 62.9 s | 38.0 - 44.8 s |
| 8-asset suite mean view gen | 43.7 s | 43.1 s |
| End-to-end 3D job (shape + mesh + 2K texture + preview) | ~95 s | 76.3 - 77.0 s |
| Resident pipeline RAM | ~26 GB (with Qwen3-8B) | ~13.8 GB |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the 6-asset showcase timings, full GB10 numbers, and negative results (including why NVFP4 degrades 4B quality and why Ref-KV is left off).

## Repository layout

```text
__init__.py                       ComfyUI custom node entrypoint (auto-patches ComfyUI-UltraTex)
pyproject.toml                    ComfyUI custom node metadata
assets/
  showcase_grid.jpg               6-asset front-view comparison (input, official 9B, GameAsset-Tex-4B)
comfyui/
  nodes.py                        GameAssetTex4BEmptyConditioning and GameAssetTex4BCompatPatch nodes
  ultratex_4b_compat.py           Load-order-safe 4B patcher (supports PEFT and ComfyUI LoRA formats)
  gameasset_tex_4b_workflow.json  Ready-to-load, fully wired ComfyUI workflow
kernels/
  blackwell_fp8_sagesla.py        Optional FP8-TW (FP32 accum) and Reference-Guaranteed SageSLA kernels (SM89+)
  triton_ops.py                   Supporting Triton ops (RMSNorm+RoPE, INT8 QK SageSLA, gated adds)
scripts/
  convert_peft_to_comfy.py        Bit-exact PEFT -> ComfyUI LoRA converter
  train_lora_all_angle_ddp.py     2-stage full-dense all-angle DDP LoRA trainer (1024px -> 1536px)
  train_fg_decoder_v2_ddp.py      1536px CC0 foreground VAE decoder trainer (L2+L1+border+edge+LPIPS)
docs/
  training.md                     Training setup, per-angle loss weights, and CLI commands
  benchmarks.md                   GB10 timings, memory numbers, and ablation notes
```

To convert a PEFT LoRA checkpoint to ComfyUI format yourself:

```bash
pip install torch safetensors
python3 scripts/convert_peft_to_comfy.py \
  --peft adapter_model.safetensors \
  --config adapter_config.json \
  --out gameasset_tex_4b_lora_comfy.safetensors
```

## Hosted service

If you do not want to run local GPUs, we host a full image-to-3D pipeline (mesh generation, UV unwrap, 2K texturing, auto-rigging, animation, and sound effects) at [www.gameasset.dev](https://www.gameasset.dev). We also use this and similar models to build 3D assets for our browser RPG, [www.theninja-rpg.com](https://www.theninja-rpg.com).

## License and attribution

- Code in this repository: MIT License ([`LICENSE`](LICENSE)).
- Model weights: Apache License 2.0 ([`NOTICE`](NOTICE)).

Independently trained and maintained by Studie-Tech ApS ([www.gameasset.dev](https://www.gameasset.dev)). Not affiliated with or endorsed by Black Forest Labs.
