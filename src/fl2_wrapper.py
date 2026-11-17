"""Florence-2 _encode_image wrapper & bridge hook utilities for training and Track B causal tests."""

from pathlib import Path
from typing import Optional
from unittest.mock import patch
import torch
import transformers.dynamic_module_utils as dmu

from .heads import CLBridgeHead, SACornHead

FLORENCE_BASE_ID = "microsoft/Florence-2-base-ft"
_orig_get_imports = dmu.get_imports


def _skip_flash(filename, *args, **kwargs):
    res = _orig_get_imports(filename, *args, **kwargs)
    if isinstance(res, list):
        return [imp for imp in res if imp != "flash_attn"]
    return None if "flash_attn" in str(filename) else res


def unwrap_florence_core(model):
    """Locate the inner Florence-2 module defining _encode_image across PEFT wrappers."""
    seen = set()

    def walk(x, depth=0):
        if depth > 6 or id(x) in seen:
            return None
        seen.add(id(x))
        if "_encode_image" in type(x).__dict__:
            return x
        for name in ("base_model", "model"):
            child = getattr(x, name, None)
            if child is not None and child is not x:
                r = walk(child, depth + 1)
                if r is not None:
                    return r
        return None

    found = walk(model)
    if found is None:
        raise RuntimeError("Could not locate inner module defining _encode_image")
    return found


def build_florence2_clbridge(
    head_kind: str = "clbridge",
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    target_modules=("q_proj", "k_proj", "v_proj", "out_proj"),
    unfreeze_img_proj: bool = True,
    device: Optional[torch.device] = None,
):
    """Construct Florence-2 LoRA + SACornHead / CLBridgeHead with _encode_image bridge hook."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    with patch("transformers.dynamic_module_utils.get_imports", _skip_flash):
        base = AutoModelForCausalLM.from_pretrained(
            FLORENCE_BASE_ID, trust_remote_code=True, torch_dtype=torch.float32
        )
    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    core = unwrap_florence_core(model)
    d_vis = core.image_projection.shape[1]

    if unfreeze_img_proj:
        core.image_projection.requires_grad_(True)
        for p in core.image_proj_norm.parameters():
            p.requires_grad_(True)

    head = CLBridgeHead(d_vis, 3, use_bridge=True) if head_kind == "clbridge" else SACornHead(d_vis, 3)

    cache = {}
    head_holder = [head]
    orig_encode = core._encode_image

    def wrapped(pixel_values):
        out = orig_encode(pixel_values)
        h_mod = head_holder[0]
        if h_mod is not None and getattr(h_mod, "use_bridge", False):
            bridged, lg = h_mod.forward_bridge(out)
            cache["feats"] = out
            cache["logits"] = lg
            return bridged.to(out.dtype)
        cache["feats"] = out
        cache["logits"] = None
        return out

    core._encode_image = wrapped
    model._feat_cache = cache
    if device is not None:
        model = model.to(device)
        head = head.to(device)
    return model, head, core
