"""Enable FLUX.2-klein-base-4B (hidden_size=3072, Qwen3-4B 7680-dim text) in ComfyUI-UltraTex."""


def install_4b_utx_compat():
    """Patch ultratex_nodes validators to accept Apache-2.0 FLUX.2-klein-base-4B."""
    import utx.core.models as utx_models
    import utx.core.sampling as utx_sampling
    import utx.simple as utx_simple

    if getattr(utx_models, "_gameasset_4b_compat", False):
        return
    orig_validate = utx_models.validate_backbone

    def _validate_4b(model, require_gguf=False):
        dm = model.model.diffusion_model
        if dm.hidden_size in (3072, 4096) and dm.patch_size == 1 and len(dm.params.axes_dim) == 4:
            return dm
        return orig_validate(model, require_gguf=require_gguf)

    utx_models.validate_backbone = _validate_4b
    utx_sampling.validate_backbone = _validate_4b
    utx_sampling._validate_text = lambda job: None
    if hasattr(utx_simple, "validate_backbone"):
        utx_simple.validate_backbone = _validate_4b
    utx_models._gameasset_4b_compat = True
