"""Enable Apache-2.0 FLUX.2-klein-base-4B (hidden_size=3072, Qwen3-4B 7680-dim text) in ComfyUI-UltraTex.

Works regardless of the folder name ComfyUI-UltraTex was installed under and supports both
PEFT-keyed (.lora_A/.lora_B) and ComfyUI-keyed (.lora_down/.lora_up) LoRA checkpoints.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import torch


def _find_ultratex_roots() -> list[str]:
    """Discover all loaded ComfyUI-UltraTex package prefixes in sys.modules."""
    roots: list[str] = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if name.endswith(".core.models") and hasattr(mod, "validate_backbone") and hasattr(mod, "apply_lora"):
            roots.append(name[: -len(".core.models")])
    if not roots:
        for candidate in ("utx", "ComfyUI-UltraTex", "comfyui_ultratex_modular", "ultratex_nodes"):
            try:
                __import__(f"{candidate}.core.models")
                roots.append(candidate)
                break
            except Exception:
                continue
    return sorted(set(roots))


def _patch_root(root: str) -> bool:
    utx_models = sys.modules.get(f"{root}.core.models")
    if utx_models is None:
        utx_models = __import__(f"{root}.core.models", fromlist=["validate_backbone"])
    if getattr(utx_models, "_gameasset_4b_compat", False):
        return True

    utx_sampling = sys.modules.get(f"{root}.core.sampling")
    if utx_sampling is None:
        try:
            utx_sampling = __import__(f"{root}.core.sampling", fromlist=["validate_backbone"])
        except Exception:
            utx_sampling = None

    utx_simple = sys.modules.get(f"{root}.simple")
    if utx_simple is None:
        try:
            utx_simple = __import__(f"{root}.simple", fromlist=["PrepareTexture"])
        except Exception:
            utx_simple = None

    orig_validate = utx_models.validate_backbone
    orig_apply_lora = utx_models.apply_lora

    def _validate_4b_or_9b(model, require_gguf=False):
        dm = model.model.diffusion_model
        if dm.hidden_size in (3072, 4096) and dm.patch_size == 1 and len(dm.params.axes_dim) == 4:
            if type(model.model.latent_format).__name__ != "Flux2":
                raise ValueError("Unsupported latent format; expected native Flux2 (128 channels).")
            return dm
        return orig_validate(model, require_gguf=require_gguf)

    def _validate_text_4b_or_9b(job):
        valid_dims = (7680, 12288)
        if len(job.positive.shape) != 3 or job.positive.shape[-1] not in valid_dims:
            raise ValueError(
                f"Expected FLUX.2 Klein conditioning with last dim in {valid_dims} "
                f"(7680 for 4B / Qwen3-4B, 12288 for 9B / Qwen3-8B), got {tuple(job.positive.shape)}."
            )
        if job.negative is not None and (
            len(job.negative.shape) != 3 or job.negative.shape[-1] != job.positive.shape[-1]
        ):
            raise ValueError(
                f"Negative conditioning shape {tuple(job.negative.shape)} does not match "
                f"positive conditioning {tuple(job.positive.shape)}."
            )

    def _apply_lora_peft_or_comfy(model, path, task, strength=1.0):
        import comfy.sd
        import comfy.utils

        dm = _validate_4b_or_9b(model)
        sd = comfy.utils.load_torch_file(str(path), safe_load=True)
        has_peft = any(".lora_A." in k for k in sd)
        if has_peft:
            return orig_apply_lora(model, path, task, strength)

        # Support native ComfyUI LoRA keys (diffusion_model.<mod>.lora_down.weight / lora_up.weight)
        down_keys = [k for k in sd if k.endswith(".lora_down.weight")]
        if not down_keys:
            raise ValueError(
                f"Unsupported LoRA format in {Path(path).name}: expected PEFT (.lora_A/.lora_B) "
                "or ComfyUI (.lora_down.weight/.lora_up.weight) keys."
            )
        digest, verified_task = utx_models.validate_adapter_task(path, task)
        modules = dict(dm.named_modules())
        converted = {}
        missing = []
        for down_k in down_keys:
            prefix = down_k[: -len(".lora_down.weight")]
            up_k = prefix + ".lora_up.weight"
            if up_k not in sd:
                raise ValueError(f"Missing lora_up.weight for {down_k}")
            mod_name = prefix.removeprefix("diffusion_model.")
            mod = modules.get(mod_name)
            down, up = sd[down_k], sd[up_k]
            if mod is None or not hasattr(mod, "in_features"):
                missing.append(mod_name)
                continue
            if (
                down.ndim != 2
                or up.ndim != 2
                or down.shape[0] != up.shape[1]
                or down.shape[1] != mod.in_features
                or up.shape[0] != mod.out_features
            ):
                raise ValueError(f"LoRA shape mismatch at {mod_name}; check 4B vs 9B base model.")
            target = f"diffusion_model.{mod_name}"
            converted[target + ".lora_down.weight"] = down
            converted[target + ".lora_up.weight"] = up
            alpha_k = prefix + ".alpha"
            alpha_val = sd[alpha_k].float() if alpha_k in sd else torch.tensor(float(down.shape[0]))
            converted[target + ".alpha"] = alpha_val

        if missing:
            raise ValueError(f"Adapter references unknown modules: {missing[:8]}")

        patched, _ = comfy.sd.load_lora_for_models(model, None, converted, float(strength), 0.0)
        expected = {
            f"diffusion_model.{k[: -len('.lora_down.weight')].removeprefix('diffusion_model.')}.weight"
            for k in down_keys
        }
        actual = {k for k in expected if len(patched.patches.get(k, ())) > len(model.patches.get(k, ()))}
        if strength != 0 and actual != expected:
            raise ValueError(f"Only {len(actual)}/{len(expected)} adapter layers matched.")

        info = utx_models.ModelInfo(utx_models.object_identity(model.model), task, digest, float(strength))
        patched.set_attachments("utx_model_info", info)
        report = {
            "stage": "apply_lora",
            "task": task,
            "sha256": digest,
            "source": str(path),
            "matched_layers": len(actual),
            "expected_layers": len(expected),
            "strength": float(strength),
            "format": "comfyui_safetensors",
            "task_verification": verified_task or "user-selected",
        }
        return patched, info, report

    utx_models.validate_backbone = _validate_4b_or_9b
    utx_models.apply_lora = _apply_lora_peft_or_comfy
    if utx_sampling is not None:
        utx_sampling.validate_backbone = _validate_4b_or_9b
        utx_sampling._validate_text = _validate_text_4b_or_9b
    if utx_simple is not None:
        if hasattr(utx_simple, "validate_backbone"):
            utx_simple.validate_backbone = _validate_4b_or_9b
        if hasattr(utx_simple, "apply_lora"):
            utx_simple.apply_lora = _apply_lora_peft_or_comfy
    utx_models._gameasset_4b_compat = True
    return True


def install_4b_utx_compat(quiet: bool = False) -> list[str]:
    """Patch all loaded ComfyUI-UltraTex modules to accept FLUX.2-klein-base-4B."""
    roots = _find_ultratex_roots()
    patched = []
    for root in roots:
        if _patch_root(root):
            patched.append(root)
    if not patched and not quiet:
        raise RuntimeError(
            "ComfyUI-UltraTex was not found in sys.modules. "
            "Install ComfyUI-UltraTex alongside this custom node."
        )
    return patched
