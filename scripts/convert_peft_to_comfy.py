#!/usr/bin/env python3
"""Convert GameAsset-Tex-4B PEFT LoRA safetensors into native ComfyUI LoRA format with parity check."""
import argparse, json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft", type=Path, required=True, help="Path to PEFT adapter_model.safetensors")
    ap.add_argument("--config", type=Path, required=True, help="Path to adapter_config.json")
    ap.add_argument("--out", type=Path, required=True, help="Output ComfyUI .safetensors path")
    a = ap.parse_args()

    peft_sd = load_file(str(a.peft))
    cfg = json.loads(a.config.read_text())
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 128)))
    comfy_sd = {}
    pairs = 0
    for k in sorted(peft_sd):
        if ".lora_A." not in k:
            continue
        up_k = k.replace(".lora_A.", ".lora_B.")
        mod_name = k.removeprefix("base_model.model.").split(".lora_A.")[0]
        prefix = f"diffusion_model.{mod_name}"
        comfy_sd[prefix + ".lora_down.weight"] = peft_sd[k].contiguous()
        comfy_sd[prefix + ".lora_up.weight"] = peft_sd[up_k].contiguous()
        comfy_sd[prefix + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
        pairs += 1

    save_file(comfy_sd, str(a.out), metadata={
        "model_name": "GameAsset-Tex-4B",
        "base_model": "black-forest-labs/FLUX.2-klein-base-4B",
        "license": "apache-2.0",
        "homepage": "https://www.gameasset.dev",
    })
    reloaded = load_file(str(a.out))
    assert len(reloaded) == pairs * 3
    for k in sorted(peft_sd):
        if ".lora_A." not in k:
            continue
        up_k = k.replace(".lora_A.", ".lora_B.")
        mod_name = k.removeprefix("base_model.model.").split(".lora_A.")[0]
        prefix = f"diffusion_model.{mod_name}"
        assert torch.equal(reloaded[prefix + ".lora_down.weight"], peft_sd[k])
        assert torch.equal(reloaded[prefix + ".lora_up.weight"], peft_sd[up_k])
    print(f"Converted {pairs} LoRA pairs (alpha={alpha}) -> {a.out} (bit-exact verified)")


if __name__ == "__main__":
    main()
