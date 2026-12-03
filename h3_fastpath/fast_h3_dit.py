"""Clone-local inference patches for Comfy's packed MiniMax H3 DiT."""
from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import lru_cache, partial
import math
from types import MethodType
from weakref import WeakKeyDictionary, WeakSet, proxy, ref

import torch
import torch.nn.functional as F

from comfy import model_management as mm, ops
from comfy.ldm.minimax import model as h3
from comfy.patcher_extension import CallbacksMP, PatcherInjection, WrappersMP
from comfy.weight_adapter.bypass import BypassForwardHook, BypassInjectionManager

PREFIX = "h3_fast_dit_v2/"
MISSING = object()
FLOATS = (torch.bfloat16, torch.float32, torch.float16)


def _cells(fn, factory):
    """Recognize a specific installed factory's nested function, never execute unknown closures."""
    code = getattr(fn, "__code__", None)
    if code is None or code not in factory.__code__.co_consts or not fn.__closure__:
        return {}
    return dict(zip(code.co_freevars, (c.cell_contents for c in fn.__closure__)))


def _turbo_factory(obj, name):
    # Comfy can import custom nodes under either a directory name or an absolute path.
    import sys
    module = sys.modules.get(obj.__module__)
    filename = getattr(module, "__file__", "") or ""
    if filename.replace("\\", "/").split("/")[-2:-1] == ["ComfyUI-MiniMax-H3-Turbo"]:
        return getattr(module, name, None)


def _bypass_specs(injection, backing):
    if isinstance(injection, LocalBypass):
        return injection.specs
    manager = _cells(injection.inject, BypassInjectionManager.create_injections).get("self")
    if (type(manager) is not BypassInjectionManager or
            _cells(injection.eject, BypassInjectionManager.create_injections).get("self") is not manager):
        return None
    # Comfy skips missing/unweighted paths at manager creation. Include only
    # installed hooks, including non-Turbo adapters sharing the manager.
    hooks = {id(h.adapter) for h in manager.hooks}
    return tuple((path, adapter, strength) for path, (adapter, strength) in manager.adapters.items()
                 if id(adapter) in hooks and hasattr(manager._get_module_by_key(backing, path), "weight"))


class _LayerForward:
    """A callable bound to the receiver without keeping its module alive."""
    def __init__(self, function, layer):
        self.function = function
        self.receiver = ref(layer)

    @property
    def __self__(self):
        return self.receiver()

    def __call__(self, *args, **kwargs):
        return self.function(self.__self__, *args, **kwargs)


def _instance_value(module, name):
    value = vars(module).get(name, MISSING)
    if (name == "forward" and isinstance(value, MethodType) and value.__self__ is module
            and value.__func__ is type(module).forward):
        return MISSING
    return value


@dataclass(eq=False)
class _Binding:
    owner: ref
    value: object
    previous: object


class Bindings:
    """Each attribute has one ordered stack shared by all FastPath siblings."""
    slots = WeakKeyDictionary()

    def __init__(self):
        self.active = WeakKeyDictionary()

    def previous(self, patcher, module, name):
        value = _instance_value(module, name)
        for frame in reversed(self.slots.get(module, {}).get(name, ())):
            if frame.value is not value or frame.owner() is patcher:
                break
            value = frame.previous
        return value

    def set(self, patcher, module, name, value):
        frame = _Binding(ref(patcher), value, _instance_value(module, name))
        self.slots.setdefault(module, {}).setdefault(name, []).append(frame)
        self.active.setdefault(patcher, []).append((ref(module), name, frame))
        setattr(module, name, value)

    def restore(self, patcher):
        for weak, name, frame in reversed(self.active.pop(patcher, [])):
            module = weak()
            if module is None:
                continue
            slots = self.slots[module]
            stack = slots[name]
            index = stack.index(frame)
            stack.pop(index)
            if index < len(stack):
                if stack[index].previous is frame.value:
                    stack[index].previous = frame.previous
            elif vars(module).get(name, MISSING) is frame.value:
                if frame.previous is MISSING:
                    delattr(module, name)
                else:
                    setattr(module, name, frame.previous)
            if not stack:
                del slots[name]
            if not slots:
                del self.slots[module]


def _mixed_linear(layer):
    cls = type(layer)
    return (isinstance(layer, ops.MixedPrecisionOp) and cls.__module__ == ops.__name__
            and cls.__qualname__.endswith("MixedPrecisionOps.Linear"))


def _native_linear(layer):
    if "forward_comfy_cast_weights" in vars(layer) or "_forward" in vars(layer):
        return False
    return (type(layer) in (torch.nn.Linear, ops.disable_weight_init.Linear, ops.manual_cast.Linear)
            or _mixed_linear(layer))


def _usable(x, y, down, up, scale):
    return (type(x) is torch.Tensor and type(y) is torch.Tensor and x.ndim >= 2 and y.ndim == x.ndim
            and x.shape[:-1] == y.shape[:-1] and x.is_contiguous() and y.is_contiguous()
            and x.numel() > 0 and y.numel() > 0 and x.dtype in FLOATS and y.dtype == x.dtype
            and x.device.type in ("cpu", "cuda") and x.device == y.device == down.device == up.device
            and down.ndim == up.ndim == 2
            and down.dtype == up.dtype == x.dtype and down.is_contiguous() and up.is_contiguous()
            and down.shape[1] == x.shape[-1] and up.shape == (y.shape[-1], down.shape[0])
            and down.shape[0] > 0 and scale is not None and math.isfinite(scale)
            and not mm.in_training and not torch.is_grad_enabled() and not torch.is_autocast_enabled(x.device.type))


def _linear_forward(module, x, *args, adapter, scale, previous, run, counter="addmm_other", fresh_output=False, **kwargs):
    original = (type(module).forward.__get__(module) if previous is MISSING else previous)
    out = original(x, *args, **kwargs)  # bias, quantization and weight patches belong to the module
    up, down = adapter.weights[:2]
    hit = (run.addmm and fresh_output and _usable(x, out, down, up, scale)
           and not out.requires_grad and not out._is_view()
           and out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr())
    if not hit:
        run.count(counter, False)
        return out.add(F.linear(F.linear(x, down.to(x.dtype)), up.to(x.dtype)), alpha=scale)
    low = F.linear(x.view(-1, x.shape[-1]), down)
    try:
        out.view(-1, out.shape[-1]).addmm_(low, up.T, beta=1.0, alpha=scale)
    except NotImplementedError:
        run.count(counter, False)
        return out.add(F.linear(low, up).reshape(out.shape), alpha=scale)
    run.count(counter, True)
    return out


class LocalBypass(PatcherInjection):
    def __init__(self, specs, run):
        self.specs = specs
        self.run = run

    def eject(self, patcher):
        pass  # Bindings removes the forwards after every other injection has unwound.

    def inject(self, patcher):
        try:
            for path, template, strength in self.specs:
                layer = patcher.model.get_submodule(path)
                adapter = deepcopy(template) if isinstance(template, torch.nn.Module) else copy(template)
                hook = BypassForwardHook(layer, adapter, strength)
                dtype = layer.weight.dtype
                hook._move_adapter_weights_to_device(patcher.load_device, dtype if dtype in FLOATS else None)
                previous = self.run.bindings.previous(patcher, layer, "forward")
                if type(adapter) is _turbo_factory(type(adapter), "_FrugalLoRA") and not adapter.is_conv:
                    up, down, alpha = adapter.weights[:3]
                    scale = (1.0 if alpha is None else alpha / down.shape[0]) * strength
                    native = previous is MISSING or (isinstance(previous, _LayerForward)
                                                      and previous.function is type(layer).forward)
                    fn = partial(_linear_forward, adapter=adapter, scale=float(scale), previous=previous,
                                 run=self.run, counter="addmm_fc1" if path.endswith(".mlp.fc1") else "addmm_other",
                                 fresh_output=native and _native_linear(layer))
                    forward = _LayerForward(fn, layer)
                else:
                    # Keep the adapter's native dispatch, with a private hook and receiver.
                    hook.module = proxy(layer)
                    hook.original_forward = _LayerForward(type(layer).forward, layer) if previous is MISSING else previous
                    forward = hook._bypass_forward
                self.run.bindings.set(patcher, layer, "comfy_force_forward", True)
                self.run.bindings.set(patcher, layer, "forward", forward)
        except BaseException:
            # ModelPatcher sets is_injected after *each* successful injection.
            # Eject only the predecessors that actually ran, then allow retry.
            completed = []
            for injection in (inj for group in patcher.injections.values() for inj in group):
                if injection is self:
                    break
                completed.append(injection)
            try:
                for injection in reversed(completed):
                    injection.eject(patcher)
            finally:
                self.run.bindings.restore(patcher)
                patcher.is_injected = False
            raise


@lru_cache(maxsize=1)
def _kernel():
    try:
        from .h3_rms_kernel import rms_segments
        from triton.errors import TritonError
    except (ImportError, OSError):
        return None, ()
    return rms_segments, (TritonError, OSError, RuntimeError)


def _eligible_norm(norm, x, shift, scale, segments):
    if (x.device.type != "cuda" or torch.version.hip or torch.is_grad_enabled()
            or mm.in_training or torch.is_autocast_enabled(x.device.type)
            or type(norm) not in (torch.nn.RMSNorm, ops.manual_cast.RMSNorm, ops.disable_weight_init.RMSNorm)
            or "forward" in vars(norm) or norm._forward_hooks or norm._forward_pre_hooks
            or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks
            or norm.weight is None or norm.eps is None or x.ndim != 2 or not x.is_contiguous()
            or x.dtype not in FLOATS or x.numel() == 0 or norm.normalized_shape != (x.shape[1],)
            or shift.ndim != 2 or scale.shape != shift.shape or scale.shape[1] != x.shape[1]
            or shift.stride(1) != 1 or scale.stride(1) != 1 or shift.dtype not in FLOATS or scale.dtype not in FLOATS
            or shift.device != x.device or scale.device != x.device):
        return False
    end = 0
    for start, stop, row in segments:
        if (type(start) is not int or type(stop) is not int or type(row) is not int or start != end
                or not start <= stop <= x.shape[0] or not 0 <= row < shift.shape[0]):
            return False
        end = stop
    return end == x.shape[0]


def _norm_mod(norm, x, shift, scale, segments, run):
    if not run.kernel_failed and _eligible_norm(norm, x, shift, scale, segments):
        kernel, unavailable = _kernel()
        if kernel is not None:
            # Keep Comfy's cast/offload stream lifetime and any active weight patches.
            comfy_norm = isinstance(norm, ops.disable_weight_init.RMSNorm)
            cast = comfy_norm and (norm.comfy_cast_weights or norm.weight_function or norm.bias_function)
            if comfy_norm:
                ops.run_every_op()
            context = norm.cast_weight(x) if cast else nullcontext((norm.weight, None))
            with context as (w, bias):
                if (bias is None and w is not None and w.ndim == 1 and w.shape[0] == x.shape[-1]
                        and w.dtype == x.dtype and w.device == x.device and w.is_contiguous()):
                    try:
                        h = kernel(x, w, shift, scale, segments, norm.eps)
                    except torch.OutOfMemoryError:
                        raise
                    except unavailable:
                        run.kernel_failed = True
                    else:
                        run.count("pointwise", True)
                        return h
    run.count("pointwise", False)
    return h3._mod_scale_shift(norm(x), shift, scale, segments)


def _block(block, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None, *, run):
    options = {} if transformer_options is None else transformer_options
    attn = block.attn if attention is None else attention
    a, b, g, c, d, k = block.adaln_proj(t_emb)
    h = _norm_mod(block.norm1, x, a, b, mod_segments, run)
    x = h3._mod_gate(x, g, attn(h, rope_freqs=rope_freqs, transformer_options=options), mod_segments)
    del h
    h = _norm_mod(block.norm2, x, c, d, mod_segments, run)
    return h3._mod_gate(x, k, block.mlp(h), mod_segments)


def _noop(patcher):
    pass


def _method_on_receiver(method, layer, dm):
    return _LayerForward(type(layer).forward if method is None else method, layer)


def _adaln_on_receiver(factory, a, b, step, use_table, grid, layer, dm):
    table = getattr(dm, "adaln_t_table", None) if use_table else None
    return factory(proxy(layer), a, b, step, table, grid)


def _forward_spec(path, fn, layer):
    if isinstance(fn, MethodType):
        source = fn.__self__
        if type(source) is type(layer) or (_mixed_linear(source) and _mixed_linear(layer)):
            return partial(_method_on_receiver, None if fn.__func__ is type(source).forward else fn.__func__)
    if path.endswith(".adaln_proj") and hasattr(fn, "__module__"):
        factory = _turbo_factory(fn, "_make_adaln_forward")
        fields = _cells(fn, factory) if factory else {}
        if {"base", "a", "b", "step", "table", "egrid"} <= fields.keys():
            return partial(_adaln_on_receiver, factory, fields["a"], fields["b"], fields["step"],
                           fields["table"] is not None, fields["egrid"])


def _capture_forwards(patcher, *, already_patched=False):
    # Keep receiver-dependent object patches in the injection lifecycle. Comfy's
    # object_patches_backup otherwise writes a self-bound method back on unpatch.
    for key, fn in list(patcher.object_patches.items()):
        if not (key.startswith("diffusion_model.") and key.endswith(".forward")):
            continue
        path = key[:-8]
        try:
            layer = patcher.model.get_submodule(path)
        except AttributeError:
            continue  # Comfy also permits object patches outside the nn.Module tree.
        factory = _forward_spec(path, fn, layer)
        if factory is None:
            continue
        if already_patched and key in patcher.object_patches_backup and vars(layer).get("forward") is fn:
            old = patcher.object_patches_backup.pop(key)
            if isinstance(old, MethodType) and old.__self__ is layer and old.__func__ is type(layer).forward:
                del layer.forward
            else:
                layer.forward = old
        patcher._h3_forward_specs[path] = factory
        del patcher.object_patches[key]


class _SparsePolicy:
    """Give each sampler/backing model its own native Sol state and each forward one sigma read."""
    def __init__(self, source, cache_window, count=None):
        self.cache_window = cache_window
        self.count = count
        self.template = copy(source)
        self.template.installed = set()
        self.template.reset()
        self.installed = WeakSet()
        self.models = ContextVar("h3_sol_models", default=None)
        self.direct_models = WeakKeyDictionary()
        self.step = ContextVar("h3_sol_step", default=None)

    def __getattr__(self, name):
        scope = self.step.get()
        return getattr(self.template if scope is None else scope[0], name)

    def dense_reason(self, options, tokens, index):
        scope = self.step.get()
        sigmas = options.get("sigmas")
        if self.cache_window and scope is not None and isinstance(sigmas, torch.Tensor):
            # The schedule passed into one stock H3 diffusion forward is invariant.
            reused = scope[1] is sigmas
            if not reused:
                scope[1:3] = [sigmas, (float(sigmas[0]),)]
            options = {**options, "sigmas": scope[2]}
            if self.count:
                self.count("sol_hoist", reused)
        elif self.count:
            self.count("sol_hoist", False)
        return self.__getattr__("dense_reason")(options, tokens, index)

    def sample(self, executor, *args, **kwargs):
        token = self.models.set(WeakKeyDictionary())
        try:
            return executor(*args, **kwargs)
        finally:
            self.models.reset(token)

    def forward(self, executor, *args, **kwargs):
        models = self.models.get()
        if models is None:
            models = self.direct_models
        model = executor.class_obj
        if model not in models:
            policy = copy(self.template)
            policy.reset()
            models[model] = policy
        policy = models[model]
        options = args[3] if len(args) > 3 else kwargs.get("transformer_options")
        sigmas = (options or {}).get("sigmas")
        host = (float(sigmas[0]),) if self.cache_window and isinstance(sigmas, torch.Tensor) else None
        token = self.step.set([policy, sigmas, host, executor.class_obj])
        try:
            return executor(*args, **kwargs)
        finally:
            self.step.reset(token)

    def cleanup(self, patcher):
        self.direct_models.pop(patcher.model.diffusion_model, None)
        self.template.reset()


class _SparseBlock:
    def __init__(self, sparse, index, policy):
        self.sparse, self.index, self.policy = sparse, index, policy

    def __call__(self, args, extra):
        original = extra["original_block"]
        step = self.policy.step.get() if isinstance(self.policy, _SparsePolicy) else None
        dm = step[3] if step is not None else None
        block = (dm.blocks[self.index] if isinstance(dm, h3.MiniMaxH3Model)
                 else _cells(original, h3.MiniMaxH3Model._run_blocks).get("block"))
        if block is None:
            return original(args)
        return self.sparse.make_h3_block_patch(block, self.index, self.policy)(args, extra)


def _retarget_sparse(clone, run):
    # Comfy's H3 sparse replacement itself closes over the block from node creation.
    # Resolve the executing block from stock _run_blocks' call-local original_block.
    options = clone.model_options["transformer_options"]
    replacements = options.get("patches_replace", {}).get("dit", {})
    if not replacements:
        return
    try:
        from comfy_extras import nodes_sparse_attention as sparse
    except ImportError:
        return
    override = _cells(options.get("optimized_attention_override"), sparse.make_attention_override)
    source = override.get("patch")
    local = None
    key = "block_sparse_attention"
    callbacks = [clone.get_callbacks(kind, key) for kind in (CallbacksMP.ON_PREPARE_STATE, CallbacksMP.ON_CLEANUP)]
    previous_local = isinstance(source, _SparsePolicy)
    if (source is not None and (previous_local or
            all(len(group) == 1 and _cells(group[0], sparse.apply_block_sparse_attention).get("patch") is source
                for group in callbacks))):
        local = _SparsePolicy(source.template if previous_local else source, run.qk, run.count)
        options["optimized_attention_override"] = override["previous"]
        sparse.install_override(local, options)
        for kind in (CallbacksMP.ON_PREPARE_STATE, CallbacksMP.ON_CLEANUP):
            clone.remove_callbacks_with_key(kind, key)
        clone.add_callback_with_key(CallbacksMP.ON_PREPARE_STATE, key, lambda p, t, opts:
                                    sparse.install_override(local, opts["transformer_options"]))
        clone.add_callback_with_key(CallbacksMP.ON_CLEANUP, key, local.cleanup)
        clone.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, key + "/h3")
        clone.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, key + "/h3")
        clone.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, key + "/h3", local.sample)
        clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, key + "/h3", local.forward)
    for key, replacement in list(replacements.items()):
        fields = (_cells(replacement, sparse.make_h3_block_patch) if not isinstance(replacement, _SparseBlock)
                  else {"block_index": replacement.index, "patch": replacement.policy})
        if not fields or len(key) != 2 or key[0] != "double_block":
            continue
        policy = local if local is not None and fields["patch"] is source else fields["patch"]
        clone.set_model_patch_replace(_SparseBlock(sparse, fields["block_index"], policy), "dit", *key)


class FastDiT:
    def __init__(self, addmm, pointwise, qk, debug):
        self.addmm, self.pointwise, self.qk = addmm, pointwise, qk
        self.stats = ContextVar("h3_fast_dit_counts", default=None) if debug else None
        self.bindings = Bindings()
        self.kernel_failed = False

    def count(self, name, hit):
        if self.stats is not None and (counts := self.stats.get()) is not None:
            counts[name, hit] += 1

    def sample(self, executor, *args, **kwargs):
        counts = Counter()
        token = self.stats.set(counts)
        try:
            return executor(*args, **kwargs)
        finally:
            self.stats.reset(token)
            values = [f"{name}={counts[name, True]}/{counts[name, False]}"
                      for name in ("addmm_fc1", "addmm_other", "pointwise", "sol_hoist")]
            print("[H3FastDiT] " + " ".join(values), flush=True)

    def localize_bypass(self, patcher, backing):
        bypass = patcher.get_injections("bypass_lora")
        if bypass:
            for i, inj in enumerate(bypass):
                if isinstance(inj, LocalBypass) and inj.run is self:
                    continue
                specs = _bypass_specs(inj, backing)
                if specs is not None:
                    bypass[i] = LocalBypass(specs, self)

    def on_clone(self, source, clone):
        clone.is_injected = False
        clone._h3_forward_specs = source._h3_forward_specs.copy()
        _capture_forwards(clone)
        self.localize_bypass(clone, source.model)

    def install(self, patcher):
        try:
            dm = patcher.model.diffusion_model
            # A later Turbo loader can add both object patches and bypass hooks
            # after its clone callback returned. This injection runs first.
            _capture_forwards(patcher, already_patched=True)
            self.localize_bypass(patcher, patcher.model)
            for path, factory in patcher._h3_forward_specs.items():
                if path + ".forward" in patcher.object_patches:
                    continue
                layer = patcher.model.get_submodule(path)
                self.bindings.set(patcher, layer, "forward", factory(layer, dm))
            if self.pointwise:
                for block in dm.blocks:
                    if type(block) is not h3.DiTBlock:
                        continue
                    original = self.bindings.previous(patcher, block, "forward")
                    if original is not MISSING and not (isinstance(original, _LayerForward)
                                                        and original.function is type(block).forward):
                        continue
                    self.bindings.set(patcher, block, "forward", _LayerForward(partial(_block, run=self), block))
        except BaseException:
            self.bindings.restore(patcher)
            raise

    def configure(self, clone):
        for key in list(clone.injections):
            if isinstance(key, str) and key.startswith(PREFIX):
                clone.remove_injections(key)
                clone.remove_callbacks_with_key(CallbacksMP.ON_EJECT_MODEL, key)
                clone.remove_callbacks_with_key(CallbacksMP.ON_CLONE, key)
        clone.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, PREFIX)
        clone._h3_forward_specs = getattr(clone, "_h3_forward_specs", {})
        _capture_forwards(clone)
        self.localize_bypass(clone, clone.model)
        _retarget_sparse(clone, self)
        # ModelPatcher compares injection keys when deciding whether siblings can share a loaded model.
        key = PREFIX + str(id(self))
        clone.injections = {key: [PatcherInjection(self.install, _noop)], **clone.injections}
        clone.add_callback_with_key(CallbacksMP.ON_EJECT_MODEL, key, self.bindings.restore)
        clone.add_callback_with_key(CallbacksMP.ON_CLONE, key, self.on_clone)
        if self.stats is not None:
            clone.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, PREFIX, self.sample)


class H3FastDiTApply:
    CATEGORY = "model/patch"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "fused_turbo_addmm": ("BOOLEAN", {"default": True}),
            "fused_pointwise": ("BOOLEAN", {"default": True}),
            "fused_qk_rope": ("BOOLEAN", {"default": True, "tooltip": "Use H3's native Kitchen/Sol fused RoPE."}),
            "debug_stats": ("BOOLEAN", {"default": False}),
        }}

    def apply(self, model, fused_turbo_addmm=True, fused_pointwise=True, fused_qk_rope=True, debug_stats=False):
        if not isinstance(model.get_model_object("diffusion_model"), h3.MiniMaxH3Model):
            raise ValueError("H3 Fast DiT requires a native MiniMax H3 diffusion model.")
        clone = model.clone()
        # clone() copies the source's is_injected flag even though the new
        # callbacks have never executed. Shared backing switches belong to Comfy.
        clone.is_injected = False
        FastDiT(fused_turbo_addmm, fused_pointwise, fused_qk_rope, debug_stats).configure(clone)
        return (clone,)

