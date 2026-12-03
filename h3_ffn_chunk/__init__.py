"""Run MiniMax H3's feed-forward in token chunks, so long clips stop needing one huge activation buffer.

At 768x1344 x 362 frames the DiT sees ~122k tokens, and each block's fc1 makes a 122k x 28672 bf16 output
(6.5 GiB) in one allocation. That is the allocation the 3 Nov worlds-003r takes died on. Chunking the token axis
caps it at chunk x 28672 x 2 bytes (1.75 GiB at 32768 tokens).

The int8 linears quantize activations per token row, and the MLP has no cross-token mixing, so the chunked
result is the same math as the full one.

Default ON at 32768 tokens (verified math-identical in bf16/int8; caps peak FFN activation at 1.75 GiB).
Set H3_FFN_CHUNK_TOKENS=0 to disable, or another positive integer to override the chunk size. Whitelist this folder
when running with --disable-all-custom-nodes.
"""
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


def chunked_forward(original, chunk):
    def forward(self, x):
        n = x.shape[0]
        if x.dim() != 2 or n <= chunk:
            return original(self, x)
        first = original(self, x[:chunk])
        out = first.new_empty((n,) + tuple(first.shape[1:]))
        out[:chunk] = first
        del first
        for start in range(chunk, n, chunk):
            out[start:start + chunk] = original(self, x[start:start + chunk])
        return out
    forward._h3_ffn_chunk = chunk
    return forward


def install(chunk):
    from comfy.ldm.minimax import model as h3
    if getattr(h3.MLP.forward, "_h3_ffn_chunk", None):
        return
    h3.MLP.forward = chunked_forward(h3.MLP.forward, chunk)
    logging.info("[H3 FFN chunk] MiniMax H3 feed-forward runs in chunks of %d tokens", chunk)


try:
    _chunk = int(os.environ.get("H3_FFN_CHUNK_TOKENS", "32768") or 0)
    if _chunk > 0:
        install(_chunk)
except Exception:
    logging.exception("[H3 FFN chunk] not installed; ComfyUI runs unpatched")
