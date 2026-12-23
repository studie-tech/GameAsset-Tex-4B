# Benchmarks and Ablations

All measurements below were collected on NVIDIA GB10 (Blackwell, 128 GB unified memory) running native `1536px` multi-view generation (6 primary views + 4 oblique fill views, 20 steps Pass 1 / 6 steps Pass 2, `taylor_p1=3`, `taylor_p2=2`, `topk=0.20`) followed by `2048x2048` `sharp_anchor_v2` UV baking.

## Per-asset view generation times

| Asset type | 9B NVFP4 baseline | GameAsset-Tex-4B (FP8) |
| --- | ---: | ---: |
| Armored character (warm / cold) | 62.9 s | 38.0 s / 44.8 s |
| Lich character | 34.3 s | 34.8 s |
| Brute creature | 50.3 s | 49.8 s |
| Robot prop | 36.1 s | 38.4 s |
| Rally car (decal heavy) | 41.4 s | 42.1 s |
| Water tower | 37.1 s | 38.2 s |
| Stone archway | 38.7 s | 40.1 s |
| Relief medallion | 48.4 s | 56.7 s |

On high-foreground-token meshes (characters with backpacks, weapons, and layered armor), DiT compute dominates and 4B runs 18 to 25 seconds faster than 9B. On smaller foreground meshes, fixed VAE decode and baking costs dominate and runtimes are similar.

## 6-asset showcase timings (identical 45k-triangle meshes)

View-generation times on NVIDIA GB10 for the six out-of-distribution showcase assets in `assets/showcase_grid.jpg` (same base meshes, seed `42`, `1536px` views -> `2048x2048` `sharp_anchor_v2` bake):

| Asset | 9B NVFP4 baseline | GameAsset-Tex-4B (FP8) | Delta |
| --- | ---: | ---: | ---: |
| Crimson Kitsune Shinobi | 42.1 s | 39.9 s | -2.2 s |
| Arcane Alchemist | 41.6 s | 39.7 s | -1.9 s |
| Amethyst Crystal Drake | 58.4 s | 53.4 s | -5.0 s |
| Runic Forest Guardian | 68.1 s | 58.4 s | -9.7 s |
| Overflowing RPG Chest | 107.7 s | 73.7 s | -34.0 s |
| Stylized Sky-Skiff | 50.7 s | 44.5 s | -6.2 s |

## End-to-end pipeline timing (3-node GB10 benchmark)

Measured across three NVIDIA GB10 worker nodes running a full image-to-3D pipeline (single input image -> 3D shape -> mesh cleanup/UVs -> GameAsset-Tex-4B 2K texture -> validation -> Blender preview):

- Node A: `77.0 s` (`shape=15.6s`, `geometry=4.9s`, `texture=55.2s`, `validate=0.9s`, `preview=1.0s`)
- Node B: `76.3 s` (`shape=15.6s`, `geometry=4.9s`, `texture=54.3s`, `validate=0.8s`, `preview=1.2s`)
- Node C: `76.6 s` (`shape=16.0s`, `geometry=4.9s`, `texture=54.2s`, `validate=0.8s`, `preview=1.2s`)

Total resident pipeline memory is ~13.8 GB (3.68 GB FP8 split DiT cache, zero text encoder resident in RAM).

## Negative results worth keeping

These optimizations worked on 9B or looked good on paper, but hurt 4B quality in controlled tests:

1. **NVFP4 on 4B (`D=3072`):** Produced 25.9% per-step relative error against BF16 and washed out texture colors. Switching to tensorwise FP8-E4M3 with FP32 accumulation (`use_fast_accum=False`) achieved `cos = 0.9976` vs BF16 with no visible color shift.
2. **Reference KV caching (`Ref-KV`):** Caching reference K/V softened eyes and fine character details on 4B. Running full-live steps with TaylorSeer (`taylor_p1=3`, `taylor_p2=2`) preserved sharp details and was faster overall.
3. **Standard sparse attention without forced reference blocks:** At `topk=0.20`, flat or symmetric meshes occasionally dropped the `t=20` RGB reference tokens from the top-k LUT, turning textures pale or white. Forcing all `t >= 20` reference K-blocks into the LUT (`make_ref_range_sla_override`) fixed this completely.
4. **White-background BBox cropping in VAE encode:** Cropping tight bounding boxes on white-background reference images altered GroupNorm statistics and washed out narrow subjects. Restricting BBox cropping to black-background normal tiles (`black_only`) kept the 2x speedup on normals with zero washout on RGB references.
