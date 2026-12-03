"""Native MOSS conditioning, aligned per-token attention bias, sigma ranges."""
from __future__ import annotations
import inspect
import math
import numbers
import torch

PREFIX = '<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n'


def byte_alphabet():
    # Standard reversible byte-level BPE alphabet used by Qwen2/Qwen3.5.
    visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
    hidden=[i for i in range(256) if i not in visible]
    return {chr(x):x for x in visible}|{chr(256+i):b for i,b in enumerate(hidden)}

BYTE_DECODER=byte_alphabet()


def token_ids(tokens):
    if len(tokens)!=1:
        raise RuntimeError('Expected one native MOSS Qwen text encoder')
    seq=next(iter(tokens.values()))
    if len(seq)!=1 or not all(isinstance(t[0],numbers.Integral) for t in seq[0]):
        raise RuntimeError('Weighted MOSS text requires one text-only Qwen token sequence (no image or embedding tokens)')
    return [int(t[0]) for t in seq[0]]


def token_bytes(hf, ids):
    try:
        return [bytes(BYTE_DECODER[c] for c in t) for t in hf.convert_ids_to_tokens(ids)]
    except (KeyError,TypeError) as e:
        raise RuntimeError('Unexpected Qwen tokenizer alphabet; cannot safely align phrase weights') from e


def bias_value(weight, strength, mapping):
    if strength==0 or weight==1: return 0.0
    if weight==0: return -min(20.0,20.0*strength)
    v=math.log(weight) if mapping=='log' else 2*(weight-1)
    return max(-20.0,min(20.0,strength*v))


def build_token_bias(clip,tokens,phrase,strength,mapping):
    ids=token_ids(tokens)
    outer=clip.tokenizer
    hf=getattr(outer,outer.clip).tokenizer
    pieces=token_bytes(hf,ids)
    full=b''.join(pieces)
    raw=phrase.text.encode('utf-8')
    if phrase.text.startswith('<|im_start|>') and full==raw:
        offset=0
    elif full==PREFIX.encode()+raw+SUFFIX.encode():
        offset=len(PREFIX.encode())
    else:
        # Refuse to attach weights to the wrong tokens if a future tokenizer/template changes.
        raise RuntimeError('Native MOSS tokenizer template/text did not match expected UTF-8 bytes; weights cannot be aligned. Update this node or use plain text.')
    byte_weights=[]
    for c,w in zip(phrase.text,phrase.weights):
        byte_weights.extend([w]*len(c.encode('utf-8')))
    # Prefer non-whitespace bytes in a token so a BPE token spanning a space and a
    # weighted word is not diluted. Mixed-weight text inside a token is averaged in logit space.
    text_end=offset+len(raw)
    biases=[]; pos=0
    for piece in pieces:
        lo=max(pos,offset); hi=min(pos+len(piece),text_end)
        indices=list(range(lo-offset,hi-offset)) if lo<hi else []
        nonwhite=[j for j in indices if raw[j] not in b' \t\r\n']
        use=nonwhite or indices
        biases.append(sum(bias_value(byte_weights[j],strength,mapping) for j in use)/len(use) if use else 0.0)
        pos+=len(piece)
    return torch.tensor([biases],dtype=torch.float32)


def add_bias(cond, bias):
    t,meta=cond
    if t.ndim!=3 or t.shape[0]!=1:
        raise RuntimeError('Expected native MOSS text conditioning [1,tokens,features]')
    if bias.shape[1]!=t.shape[1]:
        # Do not assume which end of a sequence a future encoder trims.
        raise RuntimeError(f'Qwen returned {t.shape[1]} context tokens for {bias.shape[1]} input tokens; cannot safely apply weights')
    meta=dict(meta)
    if 'context_attention_bias' in meta:
        old=meta['context_attention_bias']
        if old.shape!=bias.shape: raise RuntimeError('Existing MOSS attention bias has an unexpected shape')
        bias=old+bias.to(old)
    if torch.any(bias!=0): meta['context_attention_bias']=bias
    return [t,meta]


def verify_native_bias(model):
    diffusion=model.get_model_object('diffusion_model')
    fn=getattr(diffusion,'_forward',None)
    if fn is None or 'context_attention_bias' not in inspect.signature(fn).parameters:
        raise RuntimeError('This MOSS model/ComfyUI version does not expose native context_attention_bias. Update ComfyUI (MOSS attention-bias support merged Oct 23, 2026).')


def native_encode(clip,phrase,cache,strength,mapping):
    # Reuse the expensive Qwen embeddings even if only a phrase weight changes.
    if phrase.text not in cache:
        tokens=clip.tokenize(phrase.text)
        conds=clip.encode_from_tokens_scheduled(tokens)
        if len(conds)!=1:
            raise RuntimeError('Scheduled text-encoder hooks are not supported by this node; use a static CLIP/LoRA loader')
        cond=conds[0]
        if any(k in cond[1] for k in ('clip_start_percent','clip_end_percent','start_percent','end_percent','timestep_start','timestep_end')):
            raise RuntimeError('The CLIP conditioning has its own schedule; remove scheduled CLIP hooks')
        cache[phrase.text]=(tokens,cond)
    tokens,cond=cache[phrase.text]
    if strength and any(w!=1 for w in phrase.weights):
        return add_bias(cond,build_token_bias(clip,tokens,phrase,strength,mapping))
    return [cond[0],dict(cond[1])]


def concat(conds):
    if len(conds)==1: return conds[0]
    tensors=[c[0] for c in conds]
    t=torch.cat(tensors,dim=1)
    meta=dict(conds[0][1])
    # MOSS does not use CLIP pooled conditioning. Keep the first pooled value, as
    # standard ConditioningConcat does, and concatenate all token-aligned fields.
    for k in ('context_attention_bias','attention_mask'):
        if not any(k in c[1] for c in conds): continue
        values=[]
        template=next(c[1][k] for c in conds if k in c[1])
        for tensor,d in conds:
            v=d.get(k)
            if v is None:
                v=torch.full((tensor.shape[0],tensor.shape[1]),0 if k=='context_attention_bias' else 1,dtype=template.dtype,device=template.device)
            if tuple(v.shape)!=(tensor.shape[0],tensor.shape[1]):
                raise RuntimeError(f'Cannot concatenate MOSS {k}: shape {tuple(v.shape)} does not match text tokens')
            values.append(v.to(template))
        meta[k]=torch.cat(values,dim=1)
    return [t,meta]


def ksampler_sigmas(model,steps,sampler_name,scheduler,denoise):
    import comfy.samplers
    if not 0<denoise<=1: raise ValueError('denoise must be >0 and <=1')
    if sampler_name not in comfy.samplers.KSampler.SAMPLERS or scheduler not in comfy.samplers.KSampler.SCHEDULERS:
        raise ValueError('Unknown sampler/scheduler')
    sampler=comfy.samplers.KSampler(model,steps,torch.device('cpu'),sampler=sampler_name,scheduler=scheduler,denoise=denoise)
    sigmas=sampler.sigmas.detach().to(device='cpu',dtype=torch.float32)
    if len(sigmas)!=steps+1 or not torch.isfinite(sigmas).all() or not torch.all(sigmas[:-1]>sigmas[1:]):
        raise RuntimeError('Selected scheduler does not produce a strictly decreasing steps+1 sigma schedule; cannot map prompt transitions safely')
    return sigmas


def with_range(cond,a,b,steps,sigmas,strength):
    t,d=cond; meta=dict(d)
    # Comfy compares timestep_start/end inclusively. A shared exact boundary
    # would activate both prompts. Use adjacent representable FP32 values instead.
    if a>0: meta['timestep_start']=float(sigmas[a])
    if b<steps:
        meta['timestep_end']=float(torch.nextafter(sigmas[b],torch.tensor(float('inf'),dtype=sigmas.dtype)))
    meta['strength']=float(meta.get('strength',1.0))*strength
    return [t,meta]


def encode_schedule(clip,states,steps,sigmas,strength,mapping,cache):
    out=[]
    for a,b,parts in states:
        for branch in parts:
            c=concat([native_encode(clip,p,cache,strength,mapping) for p in branch.chunks])
            out.append(with_range(c,a,b,steps,sigmas,branch.strength))
    return out
