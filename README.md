# ComfyUI-BlipNodes

One unified ComfyUI custom-node pack bundling all custom Krea 2, MOSS-Image, and MiniMax-H3 inference optimizations, prompt-control nodes, and ready-to-load workflows.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BlipOnNobodysRadar/ComfyUI-BlipNodes.git
```

Update anytime with `git pull` inside `ComfyUI/custom_nodes/ComfyUI-BlipNodes`.
> **Note:** If you previously installed any of the individual folders (`ComfyUI-Krea2-FastPath`, `ComfyUI-Spectrum-MOSS-Krea`, `ComfyUI-H3-FastPath`, `ComfyUI-MOSS-AdvancedPrompt`, or `ComfyUI-H3-FFN-Chunk`), move or remove those old separate folders so ComfyUI doesn't register duplicate node IDs.

## Included Modules & Nodes (`9` Nodes + Automatic H3 FFN Chunking)

| Subpackage | Nodes / Hooks | What It Does |
|---|---|---|
| `krea2_fastpath` (v2.1) | `Krea2FastPathApply`, `Krea2LoraLoaderBypassModelOnly` | Fused AdaLN/RMSNorm, QK-RoPE, native 48:12 GQA SageAttention, shared INT8 quant, zero-spill Triton SwiGLU→ConvRot INT8, CUTLASS tile autotuning, and full LoRA compatibility (`1.34×–1.38×` dense, `2.28×–2.38×` stacked with Spectrum v2). |
| `spectrum_moss_krea` (v2.1) | `SpectrumApplyMOSSImage`, `SpectrumApplyKrea2` | Adaptive Chebyshev/horizon step forecasting for MOSS T2I (`7.07 s`), MOSS Image Edit `armV3` (`12.5–15.5 s`, `2.20 GB` K/V clone eliminated), and Krea 2 Raw (`17.2 s` with FastPath). |
| `h3_fastpath` (v2.0) | `H3FastDiTApply`, `H3FastVAEDecode`, `H3FastSaveVideoNVENC` | In-place `addmm_` Turbo LoRA bypass, segmented Triton RMS/AdaLN, Sol sigma hoist (`-7% to -10%` DiT), `-770 MB` DiT eviction before VAE decode, and `6×` faster hardware NVENC MP4/MKV encoding. |
| `h3_ffn_chunk` | Automatic import hook (`H3_FFN_CHUNK_TOKENS=32768`) | Math-identical MiniMax-H3 FFN token chunking capping peak FFN activation buffer at `1.75 GiB` (`-73%` FFN VRAM on long clips). Set `H3_FFN_CHUNK_TOKENS=0` to disable. |
| `moss_advanced_prompt` (v0.1.0) | `MOSSAdvancedPromptEncode`, `MOSSAdvancedPromptPreview` | Standalone Forge-style prompt scheduling + per-phrase native MOSS `context_attention_bias` weighting with schedule preview (zero extra pip packages). |

## Workflows (`workflows/`)
Copy `workflows/` into `ComfyUI/user/default/workflows/00_Hillclimb_TryMe/` (or drag any `.json` directly onto the ComfyUI canvas):
- `01_Krea2_Raw_1024_FastPathV2_SpectrumV2.json`
- `02_MOSS_T2I_1024_SpectrumV2.json`
- `03_MOSS_ImageEdit_armV3_2Stage_SpectrumV21.json` *(enforces `image_strength=0.0` on `armV3`)*
- `04_H3_Video_TurboV4_FastPathV2.json`
- `05_H3_TimeReverse_I2V_TurboV4.json`
- `06_Krea2_Raw_1024_LoRA_FastPathV21_SpectrumV2.json`
- `07_MOSS_T2I_AdvancedPrompt.json`

## Optional ComfyUI v0.45.0 Core Patch (`patches/`)
If your ComfyUI v0.45.0 install does not yet expose `"sage attention"` / `"flash attention"` in `ModelAttentionBackend` or Krea 2 `TextFusionCondition`, apply cleanly from inside your `ComfyUI/` root:
```bash
git apply custom_nodes/ComfyUI-BlipNodes/patches/comfyui_v045_sage_krea_textfusion.patch
```

## Supporting Third-Party Node (for MiniMax-H3 Turbo Workflows)
MiniMax-H3 Turbo workflows also use `ComfyUI-MiniMax-H3-Turbo` (kept separate in `custom_nodes/`).
