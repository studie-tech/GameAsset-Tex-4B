# GameAsset-Tex-4B

Apache-2.0 2K 3D mesh texturing weights, drop-in ComfyUI custom node and workflow, optional FP8/SageSLA Triton kernels, and DDP training scripts built on [`FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and CC0-1.0 [`G-buffer-TexVerse`](https://huggingface.co/datasets/YiboZhang2001/G-buffer-TexVerse).

Runs locally in standard ComfyUI on **any 12+ GB NVIDIA GPU (RTX 30, 40, and 50 series)**. No Blackwell GPU or custom kernels required.

Developed by [GameAsset.dev](https://www.gameasset.dev) (Studie-Tech ApS). We use this and similar models to create 3D game assets for our game [TheNinja-RPG](https://www.theninja-rpg.com).

![Input Reference vs Official UltraTex 9B vs GameAsset-Tex-4B on six original game assets](assets/showcase_grid.jpg)

*Identical 45k-triangle base meshes, seed `42`, `1536px` multi-view generation -> `2048x2048` `sharp_anchor_v2` bake, rendered under identical sRGB lighting. Bottom-right badges show NVIDIA GB10 view-generation time.*

## Quickstart (ComfyUI, RTX 30 / 40 / 50 series)

This repository is a drop-in ComfyUI custom node pack. You do not need to edit any Python files or download `Qwen3-4B`.

### 1. Install custom nodes

Clone into `ComfyUI/custom_nodes/` alongside [`ComfyUI-UltraTex`](https://github.com/yiboz2001/UltraTex):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/studie-tech/GameAsset-Tex-4B
```

Restart ComfyUI. The pack automatically enables `FLUX.2-klein-base-4B` (`hidden_size=3072`) in `ComfyUI-UltraTex`, accepts both PEFT and ComfyUI LoRA files, and registers `GameAssetTex4BEmptyConditioning`.

### 2. Download models

Place the Apache-2.0 base models in ComfyUI:
- `flux-2-klein-base-4b.safetensors` -> `ComfyUI/models/diffusion_models/`
- `flux2-vae.safetensors` -> `ComfyUI/models/vae/`

Place the GameAsset-Tex-4B weights (Hugging Face link will be added once published):
- `gameasset_tex_4b_lora_comfy.safetensors` (or `adapter_model.safetensors`) -> `ComfyUI/models/loras/`
- `gameasset_tex_4b_decoder.pt` (1536px CC0 foreground VAE decoder) -> `ComfyUI/models/ultratex/`
- `empty_pos_4b.pt` (precomputed empty `Qwen3-4B` conditioning, saves ~8 GB VRAM) -> `ComfyUI/models/ultratex/`

### 3. Drag and drop the workflow

Open [`comfyui/gameasset_tex_4b_workflow.json`](comfyui/gameasset_tex_4b_workflow.json) in ComfyUI, point `UTXLoadMeshV2` to your `.glb`/`.obj`/`.fbx` mesh, load a transparent PNG in `LoadImage`, and run.

### GPU and VRAM guide

| GPU class | Recommended ComfyUI `UNETLoader` dtype | Settings | Notes |
| --- | --- | --- | --- |
| 12 GB (RTX 3060, 4070, 5070) | `fp8_e4m3fn` | `empty_pos_4b.pt` + `tiled_decode=true` | Skips Qwen3-4B (~8 GB saved); fits comfortably in 12 GB |
| 16 - 24 GB (RTX 3090, 4080, 4090, 5080, 5090) | `default` (BF16) or `fp8_e4m3fn` | `empty_pos_4b.pt`, `view_res=1536`, `atlas=2048` | Full native 1536px multi-view quality |
| Ada / Hopper / Blackwell servers (RTX 40/50, H100, GB10) | Optional Triton FP8-TW kernels | `kernels/blackwell_fp8_sagesla.py` | Optional custom inference speedup (`3.68 GB` FP8 cache) |

If you prefer loading `Qwen3-4B` via `CLIPLoader` instead of `empty_pos_4b.pt`, insert the included `GameAssetTex4BCompatPatch` node between `UNETLoader` and `UTXGenerateTextureViewsV23`.

## Why this exists

Most existing UltraTex / FLUX.2 3D texturing checkpoints are trained on `FLUX.2-klein-base-9B`, which uses a non-commercial license. That blocks commercial games and indie tools from using the weights without a separate license agreement.

GameAsset-Tex-4B is trained from scratch on permissive components only:
- Base diffusion transformer: `black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0)
- Text conditioning: `Qwen/Qwen3-4B` (Apache-2.0, precomputed into `empty_pos_4b.pt`)
- Foreground VAE decoder: initialized from Apache-2.0 `flux2-vae` and fine-tuned on CC0 data
- Training dataset: all 32 shards (`43,869` objects) of `YiboZhang2001/G-buffer-TexVerse` (CC0-1.0)
- Multi-view baking pipeline: `UltraTex` (`sharp_anchor_v2`, MIT)

No 9B weights, 9B distillation, or non-commercial checkpoints were used.

## Performance summary (NVIDIA GB10)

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
