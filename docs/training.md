# Training Setup

GameAsset-Tex-4B was trained on 2x NVIDIA B300 GPUs using PyTorch DDP (`bfloat16`, native cuDNN FlashAttention) across all 32 shards (`43,869` CC0 objects) of [`YiboZhang2001/G-buffer-TexVerse`](https://huggingface.co/datasets/YiboZhang2001/G-buffer-TexVerse).

## Key choices

1. **Rank-256 LoRA across all 80 block linears (`369.6M` trainable params, 8.71% of 4B):**
   Targets `img_attn.{qkv,proj}`, `txt_attn.{qkv,proj}`, `img_mlp.{0,2}`, `txt_mlp.{0,2}` in all 5 double blocks and `linear1`, `linear2` in all 20 single blocks.
2. **100% dense attention during training:**
   Training with sparse attention (`topk=0.20`) starves small-area tiles like the top view (`view 4`), which caused dark patches on hair crowns and color bleed on shoulders in earlier runs. Full dense FlashAttention removes that failure mode.
3. **Per-view foreground-normalized all-angle loss:**
   Under flat token MSE, the top tile only accounts for 5-8% of foreground tokens. Computing MSE per view first and weighting views explicitly fixes side, back, and top quality:
   - `front = 0.70`, `left = 1.30`, `back = 1.40`, `right = 1.30`, `top = 1.60`, `bottom = 1.10`
4. **2D spatial-gradient edge loss (`t < 0.70`):**
   Adds an L1 difference on horizontal and vertical intra-tile finite differences of predicted clean latent `x1_hat` (`edge_weight=0.08` in Stage 1, `0.10` in Stage 2). This improves sharp borders, straps, and decals.
5. **Unimodal inference-matched noise schedule (`mu = 0.75`):**
   Matches the inference timestep distribution without introducing low-timestep bimodal holes. Earlier experiments with `--low-t-prob 0.35` on an over-shifted `mu = 2.02` schedule created color bleed and darkened highlights.
6. **Length-paired DDP sampling (`fg_frac`):**
   Objects are sorted by foreground pixel fraction and paired across ranks so both GPUs process nearly identical sequence lengths each step, keeping GPU utilization near 95-100%.

## Commands

### Stage 1: 1024px dense all-angle LoRA (32,000 views)

```bash
torchrun --nproc_per_node=2 scripts/train_lora_all_angle_ddp.py \
  --stage stage1-1024-r256 \
  --resolution 1024 \
  --max-steps 2000 \
  --lr 1.2e-4 --min-lr 2e-5 --warmup-steps 150 \
  --rank 256 --refs-per-obj 2 --objs-per-step 4 \
  --mu 0.75 --edge-weight 0.08 \
  --front-ref-prob 0.45 --degrade-prob 0.30 \
  --ema-decay 0.995 --save-every 250 \
  --data-dir /path/to/texverse \
  --models-dir /path/to/models \
  --out-dir ./runs/stage1_1024_r256
```

### Stage 2: 1536px richness-weighted dense fine-tune (9,600 views)

```bash
torchrun --nproc_per_node=2 scripts/train_lora_all_angle_ddp.py \
  --stage stage2-1536-r256 \
  --resolution 1536 \
  --max-steps 600 \
  --lr 4e-5 --min-lr 5e-6 --warmup-steps 40 \
  --rank 256 --refs-per-obj 2 --objs-per-step 4 \
  --mu 0.75 --edge-weight 0.10 \
  --front-ref-prob 0.45 --degrade-prob 0.30 \
  --richness-power 0.6 --grad-ckpt --max-tokens 68000 \
  --init-lora ./runs/stage1_1024_r256/checkpoint-002000/dit_lora_ema.safetensors \
  --warm-ema --ema-decay 0.995 --save-every 150 \
  --data-dir /path/to/texverse \
  --models-dir /path/to/models \
  --out-dir ./runs/stage2_1536_r256
```

### Stage 3: 1536px CC0 foreground VAE decoder (8,000 tiles)

```bash
torchrun --nproc_per_node=2 scripts/train_fg_decoder_v2_ddp.py \
  --resolution 1536 \
  --max-steps 1000 \
  --batch-size 2 --grad-accum 2 \
  --lr 3e-5 --min-lr 3e-6 --warmup-steps 60 \
  --lpips-weight 0.08 --edge-weight 0.15 \
  --data-dir /path/to/texverse \
  --models-dir /path/to/models \
  --out ./models/gameasset_tex_4b_decoder.pt
```
