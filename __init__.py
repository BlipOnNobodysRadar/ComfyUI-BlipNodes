"""ComfyUI-BlipNodes: Unified custom node pack for Krea 2, MOSS-Image, and MiniMax-H3.

Bundles:
  - Krea 2 FastPath v2.1 (LoRA-compatible quantized fused kernels + bypass loader)
  - Spectrum v2.1 for MOSS-Image (T2I + Image Edit) and Krea 2
  - MiniMax-H3 FastPath v2.0 (DiT + VAE + hardware NVENC) & default-ON 32768-token FFN chunking
  - MOSS Advanced Prompt v0.1.0 (Forge-style prompt scheduling + native attention bias)
"""
from __future__ import annotations

import logging

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_MODULES = (
    "krea2_fastpath",
    "spectrum_moss_krea",
    "h3_fastpath",
    "moss_advanced_prompt",
    "h3_ffn_chunk",
)

for _name in _MODULES:
    try:
        _mod = __import__(f"{__name__}.{_name}", fromlist=["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"])
    except Exception:
        logging.exception("[ComfyUI-BlipNodes] Failed to load submodule %s", _name)
        continue
    _classes = getattr(_mod, "NODE_CLASS_MAPPINGS", None) or {}
    _names = getattr(_mod, "NODE_DISPLAY_NAME_MAPPINGS", None) or {}
    for _k, _v in _classes.items():
        if _k in NODE_CLASS_MAPPINGS:
            logging.warning("[ComfyUI-BlipNodes] Duplicate node class %s from %s", _k, _name)
        NODE_CLASS_MAPPINGS[_k] = _v
    NODE_DISPLAY_NAME_MAPPINGS.update(_names)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
