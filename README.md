# GameAsset-Tex-4B

Apache-2.0 multi-view 3D mesh texturing weights, ComfyUI integration, Blackwell FP8/SageSLA Triton kernels, and DDP training scripts built on [`FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and CC0-1.0 [`G-buffer-TexVerse`](https://huggingface.co/datasets/YiboZhang2001/G-buffer-TexVerse).

Developed by [GameAsset.dev](https://www.gameasset.dev) (Studie-Tech ApS). We use this and similar models to create 3D game assets for our game [TheNinja-RPG](https://www.theninja-rpg.com).

![Input Reference vs Official UltraTex 9B vs GameAsset-Tex-4B on six original game assets](assets/showcase_grid.jpg)

*Identical 45k-triangle base meshes, seed `42`, `1536px` multi-view generation -> `2048x2048` `sharp_anchor_v2` bake, rendered under identical sRGB lighting. Bottom-right badges show NVIDIA GB10 view-generation time.*

## Why this exists

Most existing UltraTex / FLUX.2 3D texturing checkpoints are trained on `FLUX.2-klein-base-9B`, which uses a non-commercial license. That blocks commercial games and indie tools from using the weights without a separate license agreement.

GameAsset-Tex-4B is trained from scratch on permissive components only:
- Base diffusion transformer: `black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0)
- Text conditioning: `Qwen/Qwen3-4B` (Apache-2.0, precomputed into `empty_pos_4b.pt`)
- Foreground VAE decoder: initialized from Apache-2.0 `flux2-vae` and fine-tuned on CC0 data
- Training dataset: all 32 shards (`43,869` objects) of `YiboZhang2001/G-buffer-TexVerse` (CC0-1.0)
- Multi-view baking pipeline: `UltraTex` (`sharp_anchor_v2`, MIT)

No 9B weights, 9B distillation, or non-commercial checkpoints were used.

## Performance summary (NVIDIA GB10 Blackwell)

Native `1536px` multi-view generation (10 views) baked into a `2048x2048` UV atlas, compared against an optimized 9B NVFP4 baseline on the same 8-asset benchmark:

| Metric | 9B NVFP4 baseline | GameAsset-Tex-4B (FP8) |
| --- | ---: | ---: |
| License | Non-commercial | Apache-2.0 |
| DiT weight cache | 4.91 GB | 3.68 GB |
| Complex character (armored character) view gen | 62.9 s | 38.0 - 44.8 s |
| 8-asset suite mean view gen | 43.7 s | 43.1 s |
| End-to-end 3D job (shape + mesh + 2K texture + preview) | ~95 s | 76.3 - 77.0 s |
| Resident pipeline RAM | ~26 GB (with Qwen3-8B) | ~13.8 GB |

See [`docs/benchmarks.md`](docs/benchmarks.md) for full timings and negative results (including why NVFP4 degrades 4B quality and why Ref-KV is left off).

## Repository layout

```text
assets/
  showcase_grid.jpg               6-asset front-view comparison (input, official 9B, GameAsset-Tex-4B)
comfyui/
  ultratex_4b_compat.py           Patch to allow hidden_size=3072 (4B) in ComfyUI-UltraTex
  gameasset_tex_4b_workflow.json  Ready-to-load ComfyUI workflow
kernels/
  blackwell_fp8_sagesla.py        FP8-TW (FP32 accum) and Reference-Guaranteed SageSLA kernels
  triton_ops.py                   Supporting Triton ops (RMSNorm+RoPE, INT8 QK SageSLA, gated adds)
scripts/
  convert_peft_to_comfy.py        Bit-exact PEFT -> ComfyUI LoRA converter
  train_lora_all_angle_ddp.py     2-stage full-dense all-angle DDP LoRA trainer (1024px -> 1536px)
  train_fg_decoder_v2_ddp.py      1536px CC0 foreground VAE decoder trainer (L2+L1+border+edge+LPIPS)
docs/
  training.md                     Training setup, per-angle loss weights, and CLI commands
  benchmarks.md                   GB10 timings, memory numbers, and ablation notes
```

## Quickstart (ComfyUI)

1. Place base Apache-2.0 models in ComfyUI:
   - `flux-2-klein-base-4b.safetensors` in `ComfyUI/models/diffusion_models/`
   - `flux2-vae.safetensors` in `ComfyUI/models/vae/`
2. Download the GameAsset-Tex-4B weights (Hugging Face release coming next; link will be added here):
   - `gameasset_tex_4b_lora_comfy.safetensors` (rank 256, 80 layer pairs) in `ComfyUI/models/loras/`
   - `gameasset_tex_4b_decoder.pt` (1536px CC0 foreground decoder) in `ComfyUI/models/ultratex/`
   - `empty_pos_4b.pt` (optional, skips loading Qwen3-4B and saves ~8 GB VRAM) in `ComfyUI/models/ultratex/`
3. Import `comfyui/ultratex_4b_compat.py` and call `install_4b_utx_compat()` after loading `ComfyUI-UltraTex`.
4. Open `comfyui/gameasset_tex_4b_workflow.json` (`view_res=1536`, `steps=20`, `extra_steps=6`, `topk=0.20`, `baker=sharp_anchor_v2`, `atlas=2048`).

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
