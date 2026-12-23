"""ComfyUI custom node entrypoint for GameAsset-Tex-4B.

Clone this repository into ComfyUI/custom_nodes/GameAsset-Tex-4B to:
1. Automatically enable FLUX.2-klein-base-4B (hidden_size=3072) in ComfyUI-UltraTex.
2. Add the GameAssetTex4BEmptyConditioning node (loads empty_pos_4b.pt, skipping Qwen3-4B and saving ~8 GB VRAM).
3. Add the GameAssetTex4BCompatPatch pass-through node for standard Qwen3-4B workflows.
"""
from __future__ import annotations

from .comfyui.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .comfyui.ultratex_4b_compat import install_4b_utx_compat

# Best-effort patch on startup if ComfyUI-UltraTex is already loaded.
# Nodes also re-check at execution time so custom_nodes load order never matters.
try:
    install_4b_utx_compat(quiet=True)
except Exception:
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
