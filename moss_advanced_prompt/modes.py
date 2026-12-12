"""Image edit and spatial regional modes for the existing advanced MOSS parser.

No new packages, model patches, or global monkeypatches. Region masks blend full
canvas predictions using ComfyUI's native conditioning masks (not attention coupling).
"""
from __future__ import annotations

import math
import numbers
import torch

from .syntax import schedule, branches, describe, WeightedText, Branch
from .encoding import (
    PREFIX, SUFFIX, token_bytes, bias_value, add_bias, native_encode, concat,
    verify_native_bias, ksampler_sigmas, with_range, encode_schedule,
)
from .nodes import MOSSAdvancedPromptEncode


EDIT_FORMATS = {
    "Moss-Image-Edit": ("index_timestep_zero_text_start", False),
    "ai-toolkit": ("index_timestep_zero_isolated", True),
    "ai-toolkit (kv_cache off)": ("index_timestep_zero", True),
}
IMAGE_MARKER = "<|image_pad|>"
IMAGE_PREFIX = "<|vision_start|>" + IMAGE_MARKER + "<|vision_end|>"


def states(text, steps):
    return [(a, b, branches(p)) for a, b, p in schedule(text, steps)]


def weighted_states(items):
    return any(w != 1 for _, _, bs in items
               for branch in bs for chunk in branch.chunks for w in chunk.weights)


def prepare_references(vae, images, edit_format, image_strength):
    import comfy.utils
    method, use_vision = EDIT_FORMATS[edit_format]
    if not 0 <= image_strength <= 100:
        raise ValueError("image_strength must be between 0 and 100")
    refs = []
    vision = []
    for image in images:
        if image is None:
            continue
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
            raise ValueError("Each MOSS reference must be a single RGB IMAGE, not an image batch")
        refs.append(vae.encode(image[..., :3]))
        if use_vision and image_strength > 0:
            h, w = image.shape[1:3]
            scale = min(1.0, math.sqrt(384 * 384 / (h * w)))
            vision.append(comfy.utils.common_upscale(
                image[..., :3].movedim(-1, 1), max(1, round(w * scale)),
                max(1, round(h * scale)), "area", "disabled").movedim(1, -1))
    if not refs:
        raise ValueError("Connect at least one reference image")
    return method, refs, vision


def vision_token_count(token):
    from comfy.text_encoders.qwen_vl import process_qwen2vl_images
    _, grid = process_qwen2vl_images(token["data"], patch_size=16)
    return int(grid[0, 0] * grid[0, 1] * grid[0, 2]) // 4


def vision_bias(clip, tokens, phrase, marker_prefix, strength, mapping, image_strength):
    """Align prompt bytes and expand one image placeholder to its actual vision-token count."""
    sequences = next(iter(tokens.values())) if len(tokens) == 1 else []
    if len(sequences) != 1:
        raise RuntimeError("Expected one native MOSS Qwen sequence")
    outer = clip.tokenizer
    hf = getattr(outer, outer.clip).tokenizer
    pieces = []
    for pair in sequences[0]:
        token = pair[0]
        if isinstance(token, numbers.Integral):
            pieces.append((token_bytes(hf, [int(token)])[0], 1, False))
        elif isinstance(token, dict) and token.get("type") == "image":
            pieces.append((IMAGE_MARKER.encode(), vision_token_count(token), True))
        else:
            raise RuntimeError("Unexpected MOSS vision token; cannot safely align weights")
    text = marker_prefix + phrase.text
    full = b"".join(piece for piece, _, _ in pieces)
    if full != (PREFIX + text + SUFFIX).encode("utf-8"):
        raise RuntimeError("MOSS vision tokenizer template mismatch; cannot align weighted image-edit prompt")
    raw = phrase.text.encode("utf-8")
    offset = len((PREFIX + marker_prefix).encode("utf-8"))
    end = offset + len(raw)
    byte_weights = []
    for char, weight in zip(phrase.text, phrase.weights):
        byte_weights.extend([weight] * len(char.encode("utf-8")))
    values = []
    pos = 0
    for piece, count, is_image in pieces:
        if count < 1:
            raise RuntimeError("Invalid MOSS vision-token count")
        if is_image:
            values.extend([math.log(image_strength)] * count)
        else:
            lo, hi = max(pos, offset), min(pos + len(piece), end)
            indices = list(range(lo - offset, hi - offset)) if lo < hi else []
            nonwhite = [i for i in indices if raw[i] not in b" \t\r\n"]
            use = nonwhite or indices
            values.append(sum(bias_value(byte_weights[i], strength, mapping)
                              for i in use) / len(use) if use else 0.0)
        pos += len(piece)
    return torch.tensor([values], dtype=torch.float32)


def encode_vision_chunk(clip, phrase, vision, cache, strength, mapping, image_strength):
    marker_prefix = "".join("Picture {}: {}".format(i + 1, IMAGE_PREFIX)
                            for i in range(len(vision)))
    key = ("vision", phrase.text)
    if key not in cache:
        tokens = clip.tokenize(marker_prefix + phrase.text, images=vision)
        conds = clip.encode_from_tokens_scheduled(tokens)
        if len(conds) != 1 or any(k in conds[0][1] for k in
            ("clip_start_percent", "clip_end_percent", "start_percent", "end_percent",
             "timestep_start", "timestep_end")):
            raise RuntimeError("Scheduled CLIP hooks are not supported")
        cache[key] = (tokens, conds[0])
    tokens, cond = cache[key]
    if image_strength != 1 or (strength and any(w != 1 for w in phrase.weights)):
        return add_bias(cond, vision_bias(clip, tokens, phrase, marker_prefix,
                                         strength, mapping, image_strength))
    return [cond[0], dict(cond[1])]


def encode_edit_states(clip, items, steps, sigmas, strength, mapping,
                       cache, method, refs, vision, image_strength):
    result = []
    for a, b, bs in items:
        for branch in bs:
            chunks = []
            for i, phrase in enumerate(branch.chunks):
                # Include Qwen image context once per branch; BREAK/CAT text
                # chunks after the first are independently encoded as in T2I.
                c = (encode_vision_chunk(clip, phrase, vision, cache, strength,
                                         mapping, image_strength)
                     if vision and i == 0 else
                     native_encode(clip, phrase, cache, strength, mapping))
                chunks.append(c)
            c = concat(chunks)
            meta = dict(c[1])
            meta["reference_latents"] = refs
            meta["reference_latents_method"] = method
            result.append(with_range([c[0], meta], a, b, steps, sigmas, branch.strength))
    return result


class MOSSAdvancedEditPromptEncode:
    @classmethod
    def INPUT_TYPES(cls):
        required = dict(MOSSAdvancedPromptEncode.INPUT_TYPES()["required"])
        required["positive"] = ("STRING", {"multiline": True, "dynamicPrompts": False,
            "default": "Change only the (jacket:1.3) to [red:blue:0.5]. Keep the rest unchanged."})
        required["vae"] = ("VAE",)
        required["image_1"] = ("IMAGE",)
        required["edit_format"] = (list(EDIT_FORMATS), {"default": "Moss-Image-Edit"})
        required["image_strength"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.05})
        return {"required": required,
                "optional": {f"image_{i}": ("IMAGE",) for i in range(2, 5)}}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING")
    RETURN_NAMES = ("positive", "negative", "schedule_preview")
    FUNCTION = "encode"
    CATEGORY = "conditioning/moss_image"
    DESCRIPTION = "Forge-style MOSS edit prompts, reference latents and optional Qwen vision tokens. Match edit_format to your edit LoRA."

    def encode(self, model, clip, positive, negative, steps, sampler_name, scheduler,
               denoise, weight_strength, weight_mapping, vae, image_1, edit_format,
               image_strength, image_2=None, image_3=None, image_4=None):
        pos, neg = states(positive, steps), states(negative, steps)
        sigmas = ksampler_sigmas(model, steps, sampler_name, scheduler, denoise)
        if (weight_strength and weighted_states(pos + neg)) or (
                EDIT_FORMATS[edit_format][1] and image_strength not in (0, 1)):
            verify_native_bias(model)
        method, refs, vision = prepare_references(
            vae, [image_1, image_2, image_3, image_4], edit_format, image_strength)
        cache = {}
        def encode(items):
            return encode_edit_states(clip, items, steps, sigmas, weight_strength,
                weight_mapping, cache, method, refs, vision, image_strength)
        p, n = encode(pos), encode(neg)
        report = (f"EDIT FORMAT: {edit_format} | {len(refs)} latent refs | {len(vision)} Qwen vision refs\n"
                  + "POSITIVE\n" + describe(positive, steps) + "\n\nNEGATIVE\n" + describe(negative, steps))
        return p, n, report


def parse_regions(text):
    """Each line: x,y,width,height | prompt. All coordinates are normalized."""
    result = []
    for line_num, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        coords, sep, prompt = line.partition("|")
        try:
            rect = tuple(float(x.strip()) for x in coords.split(","))
            if not sep or len(rect) != 4 or not prompt.strip() or not all(math.isfinite(x) for x in rect):
                raise ValueError()
            x, y, w, h = rect
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > 1+1e-9 or y+h > 1+1e-9:
                raise ValueError()
        except ValueError as exc:
            raise ValueError(f"Region line {line_num}: expected x,y,width,height | prompt in 0..1 canvas coordinates") from exc
        result.append((rect, prompt.strip()))
    if len(result) > 16:
        raise ValueError("Use no more than 16 regions")
    return result


def region_masks(rectangles, width, height, feather):
    if width < 16 or height < 16 or width % 16 or height % 16:
        raise ValueError("MOSS canvas dimensions must be positive multiples of 16")
    if not 0 <= feather <= 0.5:
        raise ValueError("feather must be in 0..0.5")
    # Match EmptyFlux2LatentImage's 16x downsampling; masks are [B,H,W].
    xx = (torch.arange(width // 16, dtype=torch.float32) + 0.5) / (width // 16)
    yy = (torch.arange(height // 16, dtype=torch.float32) + 0.5) / (height // 16)
    def axis(values, start, end):
        if feather == 0:
            return ((values >= start) & (values < end)).float()
        left = ((values-start)/feather + 0.5).clamp(0, 1) if start > 0 else torch.ones_like(values)
        right = ((end-values)/feather + 0.5).clamp(0, 1) if end < 1-1e-9 else torch.ones_like(values)
        return torch.minimum(left, right)
    masks = []
    for x, y, w, h in rectangles:
        m = (axis(yy,y,y+h)[:, None] * axis(xx,x,x+w)[None,:]).unsqueeze(0)
        if not torch.any(m > 0):
            raise ValueError("A region is smaller than the latent grid; enlarge it")
        masks.append(m)
    total = sum(masks, torch.zeros((1,height//16,width//16)))
    norm = total.clamp(min=1)
    return [m/norm for m in masks], (1-total).clamp(0,1)


def join_phrase(a, b):
    if not a.text: return b
    if not b.text: return a
    return WeightedText(a.text + ", " + b.text, a.weights + (1.,1.) + b.weights)


def combine_branches(global_branches, local_branches):
    """Preserve the global prompt in each regional AND branch, including CAT."""
    result = []
    for g in global_branches:
        for r in local_branches:
            chunks = g.chunks[:-1] + (join_phrase(g.chunks[-1], r.chunks[0]),) + r.chunks[1:]
            result.append(Branch(chunks, g.strength*r.strength))
    total = sum(b.strength for b in result)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid combined global/regional branch strength")
    return tuple(Branch(b.chunks, b.strength/total) for b in result)


def combine_states(global_states, local_states):
    # Merge the two schedules at their real outer-step boundaries.
    i = j = 0
    out = []
    while i < len(global_states) and j < len(local_states):
        ga, gb, g = global_states[i]
        ra, rb, r = local_states[j]
        a, b = max(ga, ra), min(gb, rb)
        if a < b:
            out.append((a,b,combine_branches(g,r)))
        if gb <= rb: i += 1
        if rb <= gb: j += 1
    return out


def mask_conditioning(conds, mask):
    result = []
    for tensor, meta in conds:
        d = dict(meta)
        d["mask"] = mask
        d["mask_strength"] = 1.0
        d["set_area_to_bounds"] = False
        result.append([tensor,d])
    return result


class MOSSRegionalPromptEncode:
    @classmethod
    def INPUT_TYPES(cls):
        required = dict(MOSSAdvancedPromptEncode.INPUT_TYPES()["required"])
        required["positive"] = ("STRING", {"multiline":True,"dynamicPrompts":False,
            "default":"Wide composition, two ceramic vases, neutral studio background"})
        required["regions"] = ("STRING", {"multiline":True,"dynamicPrompts":False,
            "default":"0,0,0.5,1 | (red vase:1.3)\n0.5,0,0.5,1 | [green:blue:0.5] vase"})
        required["width"] = ("INT", {"default":1024,"min":16,"max":16384,"step":16})
        required["height"] = ("INT", {"default":1024,"min":16,"max":16384,"step":16})
        required["feather"] = ("FLOAT", {"default":0.05,"min":0.0,"max":0.5,"step":0.01})
        return {"required": required}

    RETURN_TYPES = ("CONDITIONING","CONDITIONING","STRING")
    RETURN_NAMES = ("positive","negative","schedule_preview")
    FUNCTION = "encode"
    CATEGORY = "conditioning/moss_image"
    DESCRIPTION = "Global prompt plus per-region Forge-style prompts, using feathered spatial masks to blend full-canvas MOSS predictions."

    def encode(self,model,clip,positive,negative,steps,sampler_name,scheduler,denoise,
               weight_strength,weight_mapping,regions,width,height,feather):
        specs = parse_regions(regions)
        if not specs:
            return MOSSAdvancedPromptEncode().encode(model,clip,positive,negative,steps,
                sampler_name,scheduler,denoise,weight_strength,weight_mapping)
        masks, background = region_masks([r for r,_ in specs],width,height,feather)
        g,n = states(positive,steps),states(negative,steps)
        locals_ = [states(text,steps) for _,text in specs]
        combined = [combine_states(g,r) for r in locals_]
        if weight_strength and weighted_states(g+n+[s for sub in locals_ for s in sub]):
            verify_native_bias(model)
        sigmas = ksampler_sigmas(model,steps,sampler_name,scheduler,denoise)
        cache = {}
        def encode(items):
            return encode_schedule(clip,items,steps,sigmas,weight_strength,weight_mapping,cache)
        p = []
        if torch.any(background > 0):
            # Normalize global AND branch weights on the background as on regions.
            empty = states("", steps)
            p.extend(mask_conditioning(encode(combine_states(g,empty)),background))
        for item,mask in zip(combined,masks):
            p.extend(mask_conditioning(encode(item),mask))
        report = "GLOBAL\n"+describe(positive,steps)+"\n\nNEGATIVE\n"+describe(negative,steps)
        for i,(rect,text) in enumerate(specs,1):
            report += "\n\nREGION "+str(i)+" "+str(rect)+"\n"+describe(text,steps)
        return p,encode(n),report


NODE_CLASS_MAPPINGS = {
    "MOSSAdvancedEditPromptEncode": MOSSAdvancedEditPromptEncode,
    "MOSSRegionalPromptEncode": MOSSRegionalPromptEncode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MOSSAdvancedEditPromptEncode": "MOSS: Advanced Edit Prompt Encode",
    "MOSSRegionalPromptEncode": "MOSS: Regional Prompt Encode",
}
