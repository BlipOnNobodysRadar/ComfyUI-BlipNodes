# ComfyUI-BlipNodes

One unified ComfyUI custom-node pack bundling all custom Krea 2, MOSS-Image, and MiniMax-H3 inference optimizations, prompt-control nodes, and ready-to-load workflows.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BlipOnNobodysRadar/ComfyUI-BlipNodes.git
```

Update with `git pull --ff-only` inside `ComfyUI/custom_nodes/ComfyUI-BlipNodes`.
Restart ComfyUI, refresh the browser and reopen the updated workflow from this checkout.
Previously saved copies keep their old graph and controls.

> **Note:** If you previously installed any of the individual folders (`ComfyUI-Krea2-FastPath`, `ComfyUI-Spectrum-MOSS-Krea`, `ComfyUI-H3-FastPath`, `ComfyUI-MOSS-AdvancedPrompt`, or `ComfyUI-H3-FFN-Chunk`), move or remove those old separate folders so ComfyUI doesn't register duplicate node IDs.

## Included Modules & Nodes (`11` Nodes + Automatic H3 FFN Chunking)

| Subpackage | Nodes / Hooks | What It Does |
|---|---|---|
| `krea2_fastpath` (v2.1) | `Krea2FastPathApply`, `Krea2LoraLoaderBypassModelOnly` | Fused AdaLN/RMSNorm, QK-RoPE, native 48:12 GQA SageAttention, shared INT8 quant, zero-spill Triton SwiGLU→ConvRot INT8, CUTLASS tile autotuning, and full LoRA compatibility (`1.34×–1.38×` dense, `2.28×–2.38×` stacked with Spectrum v2). |
| `spectrum_moss_krea` (v2.1) | `SpectrumApplyMOSSImage`, `SpectrumApplyKrea2` | Adaptive Chebyshev/horizon step forecasting for MOSS T2I (`7.07 s`), MOSS Image Edit `armV3` (`12.5–15.5 s`, `2.20 GB` K/V clone eliminated), and Krea 2 Raw (`17.2 s` with FastPath). |
| `h3_fastpath` (v2.0) | `H3FastDiTApply`, `H3FastVAEDecode`, `H3FastSaveVideoNVENC` | In-place `addmm_` Turbo LoRA bypass, segmented Triton RMS/AdaLN, Sol sigma hoist (`-7% to -10%` DiT), `-770 MB` DiT eviction before VAE decode, and `6×` faster hardware NVENC MP4/MKV encoding. |
| `h3_ffn_chunk` | Automatic import hook (`H3_FFN_CHUNK_TOKENS=32768`) | Math-identical MiniMax-H3 FFN token chunking capping peak FFN activation buffer at `1.75 GiB` (`-73%` FFN VRAM on long clips). Set `H3_FFN_CHUNK_TOKENS=0` to disable. |
| `moss_advanced_prompt` (v0.2.0) | `MOSSAdvancedPromptEncode`, `MOSSAdvancedPromptPreview`, `MOSSAdvancedEditPromptEncode`, `MOSSRegionalPromptEncode` | Native JSON layouts, Forge-style scheduling, per-phrase attention weighting, image edit references, masked regional prompting, and schedule preview (zero extra pip packages). |

## Workflows (`workflows/`)
Copy `workflows/` into `ComfyUI/user/default/workflows/00_Hillclimb_TryMe/` (or drag any `.json` directly onto the ComfyUI canvas):
- `01_Krea2_Raw_1024_FastPathV2_SpectrumV2.json`
- `02_MOSS_T2I_1024_SpectrumV2.json`
- `03_MOSS_ImageEdit_armV3_2Stage_SpectrumV21.json` *(enforces `image_strength=0.0` on `armV3`)*
- `04_H3_Video_TurboV4_FastPathV2.json`
- `05_H3_TimeReverse_I2V_TurboV4.json`
- `06_Krea2_Raw_1024_LoRA_FastPathV21_SpectrumV2.json`
- [07_MOSS_T2I_AdvancedPrompt.json](workflows/07_MOSS_T2I_AdvancedPrompt.json) (plain text or native JSON layout, optional Spectrum and SageAttention)
- `08_MOSS_ImageEdit_AdvancedPrompt.json`
- `09_MOSS_Regional_AdvancedPrompt.json`


## MOSS Advanced Prompt modes

All three modes use the same standalone parser, so integer and fractional
schedules can be mixed: `[style::5]`, `[style::0.5]`, `[a|b]`, `(word:1.3)`, `BREAK`, `CAT`, `AND` and backslash escapes.
The existing T2I node and workflow are unchanged. Set steps, sampler, scheduler
and denoise identically on the encoder and sampler; the bundled subgraphs
share these settings. Weighting uses native MOSS diffusion attention bias, not
Qwen encoder weighting. ComfyUI must have native MOSS attention-bias and edit support.

### Workflow 07 · Native MOSS layout

Open [07_MOSS_T2I_AdvancedPrompt.json](workflows/07_MOSS_T2I_AdvancedPrompt.json).
The positive prompt accepts plain text or a complete [MOSS layout](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#layout-prompts-experimental).
Keep the example at 1024 × 1024 for the first run.

```json
{
  "summary": {"canvas":"single","caption":"Studio photograph of two ceramic vases on an oak table, (soft side lighting:1.15)."},
  "items": [
    {"label":"object","caption":"Tall (red glaze:1.3) vase","bbox":[-340,-430,300,-70]},
    {"label":"object","caption":"Round [green:blue:0.5] vase","bbox":[-170,50,300,450]}
  ],
  "bbox_coord_space":"abs_centralized",
  "bbox_format":"yxyx"
}
```

- `summary.caption` describes the scene. Each `items[].caption` controls one subject.
  The example emphasizes the lighting and the left vase's red glaze. At 25 steps,
  the right vase uses green for steps 1–12 and blue for steps 13–25.
- Use `(glaze:[1:1.4:0.5])` to change emphasis halfway through without changing the word.
  Start with `weight_mapping=log` and `weight_strength=1`. Strength 0 disables bias
  while keeping the schedule. The preview retains weight annotations for inspection.
- Keep array brackets as written. Boxes are `[top, left, bottom, right]` in pixels
  from the center, increasing down and right. Recalculate them when resizing.
  For literal brackets inside a caption, use JSON escapes such as `"\\[SALE\\]"`.
- Only captions interpret scheduling and weighting. Lettering in `text`, labels,
  boxes and other metadata stay literal. `AND`, `BREAK` and `CAT` inside captions
  stay words. Each schedule interval sends one complete JSON prompt to MOSS.
  Placement is model-guided. Use workflow 09 for explicit masks.

**Spectrum + Sage** starts on in workflow 07. It uses workflow 02's Spectrum settings
and requests SageAttention when ComfyUI has registered it. Otherwise Spectrum
keeps your existing attention backend. No separate backend patch is required for
this toggle. Turn it off to bypass both changes while retaining the independent
SLG setting. The encoder and sampler share the selected model.

Forecasting can change output. Compare both settings with a fixed seed.
Frequent caption changes can reduce speed gains. If you want Spectrum alone,
open the subgraph and disable `prefer_sage` on Spectrum Apply MOSS-Image.
Existing Spectrum nodes default to leaving the backend alone.

### Image edit

Load workflow 08, select a source image, and choose the edit LoRA. The primary
source is scaled to 1 MP, preserving the aspect ratio and output size. For
lower VRAM, decrease the megapixel setting. The workflow uses the upstream
Moss-Image-Edit defaults (30 steps, Euler/normal, CFG 4, SLG layer 22 through
the run). The default edit LoRA is
[`moss_image_edit_lora_rank_64_bf16.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/loras).

- Moss-Image-Edit: latent-reference format for that LoRA.
- ai-toolkit: isolated reference K/V layout. For armV3 latent-only usage, select
  your armV3 LoRA, ai-toolkit format, and image_strength = 0.
- ai-toolkit (kv_cache off): use only for LoRAs trained with this layout.

Up to four single-image references; resize extra refs before connecting them.
References are VAE-encoded once per node execution and shared by positive and
negative schedules. image_strength applies only to Qwen vision tokens when
the selected format uses them (zero disables Qwen vision, not the latent refs).
BREAK/CAT attaches Qwen vision to the first chunk per branch only. No
inline LoRA loading, negative phrase weights, or scheduled CLIP hooks.

### Regional prompting

Load workflow 09. Positive is the shared global prompt. Negative applies to
the entire canvas. Enter one rectangle per line as
`x,y,width,height | prompt` (normalized coordinates, top-left origin).
For example:

```text
0,0,0.5,1 | (red hair:1.3), green eyes
0.5,0,0.5,1 | [black:blonde:0.5] hair, blue eyes
```

All local prompts use the same scheduling and weighting syntax. Global and
regional schedules are merged; the global text is included in each regional
AND branch. Regions can overlap; feather is the fractional soft-edge width.
Overlap is normalized, and uncovered areas receive the global prompt. An
empty region list falls back to ordinary T2I. Maximum 16 rectangles.

This is masked full-canvas diffusion prediction blending, not hard
segmentation or attention coupling. Each active region/AND branch costs
additional model evaluation; start with two regions on a 3060. Leave Spectrum off for initial
masked-region tests in workflow 09. Live checkpoint behavior for masked
regions and workflow 07’s scheduled layouts still needs GPU testing.

Run the CPU tests in the ComfyUI Python environment:
`python -m unittest discover -s tests -v`.


## Optional ComfyUI v0.45.0 Core Patch (`patches/`)
If your ComfyUI v0.45.0 install does not yet expose `"sage attention"` / `"flash attention"` in `ModelAttentionBackend` or Krea 2 `TextFusionCondition`, apply cleanly from inside your `ComfyUI/` root:
```bash
git apply custom_nodes/ComfyUI-BlipNodes/patches/comfyui_v045_sage_krea_textfusion.patch
```

## Supporting Third-Party Node (for MiniMax-H3 Turbo Workflows)
MiniMax-H3 Turbo workflows also use `ComfyUI-MiniMax-H3-Turbo` (kept separate in `custom_nodes/`).
