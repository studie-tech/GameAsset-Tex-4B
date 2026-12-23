"""ComfyUI nodes for GameAsset-Tex-4B (universal RTX 30/40/50/Blackwell support)."""
from __future__ import annotations

from pathlib import Path
import torch

from .ultratex_4b_compat import install_4b_utx_compat


def _find_empty_pos_files() -> list[str]:
    try:
        import folder_paths

        utx_dir = Path(folder_paths.models_dir) / "ultratex"
        folder_paths.add_model_folder_path("ultratex", str(utx_dir))
        found = []
        for root in folder_paths.get_folder_paths("ultratex"):
            p = Path(root)
            if p.is_dir():
                for f in sorted(p.glob("*.pt")):
                    if f.name not in found:
                        found.append(f.name)
        if "empty_pos_4b.pt" not in found:
            found.insert(0, "empty_pos_4b.pt")
        return found
    except Exception:
        return ["empty_pos_4b.pt"]


def _resolve_empty_pos(filename: str) -> Path:
    direct = Path(filename)
    if direct.is_file():
        return direct
    import folder_paths

    utx_dir = Path(folder_paths.models_dir) / "ultratex"
    folder_paths.add_model_folder_path("ultratex", str(utx_dir))
    for group in ("ultratex", "loras", "clip", "text_encoders"):
        try:
            resolved = folder_paths.get_full_path(group, filename)
            if resolved and Path(resolved).is_file():
                return Path(resolved)
        except Exception:
            continue
    raise FileNotFoundError(
        f"Could not find '{filename}'. Place empty_pos_4b.pt in ComfyUI/models/ultratex/."
    )


class GameAssetTex4BEmptyConditioning:
    """Load precomputed Qwen3-4B empty conditioning (saves ~8 GB VRAM) and enable 4B UltraTex support."""

    CATEGORY = "GameAsset-Tex-4B"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "empty_pos_file": (_find_empty_pos_files(),),
            }
        }

    def load(self, empty_pos_file: str):
        install_4b_utx_compat(quiet=True)
        path = _resolve_empty_pos(empty_pos_file)
        data = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(data, dict):
            tensor = data.get("ctx_raw", data.get("ctx"))
            if tensor is None:
                raise ValueError(f"{path.name} missing 'ctx_raw' tensor.")
            conditioning = [(tensor.to(torch.bfloat16), {})]
        elif isinstance(data, list) and data:
            conditioning = data
        else:
            raise ValueError(f"Unrecognized conditioning format in {path.name}.")
        return (conditioning,)


class GameAssetTex4BCompatPatch:
    """Pass-through MODEL node that enables FLUX.2-klein-base-4B in ComfyUI-UltraTex."""

    CATEGORY = "GameAsset-Tex-4B"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
            }
        }

    def patch(self, model):
        install_4b_utx_compat(quiet=True)
        return (model,)


NODE_CLASS_MAPPINGS = {
    "GameAssetTex4BEmptyConditioning": GameAssetTex4BEmptyConditioning,
    "GameAssetTex4BCompatPatch": GameAssetTex4BCompatPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GameAssetTex4BEmptyConditioning": "GameAsset-Tex-4B Empty Conditioning (No Qwen3)",
    "GameAssetTex4BCompatPatch": "GameAsset-Tex-4B UltraTex Compatibility Patch",
}
