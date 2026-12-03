"""Instance patches for the ComfyUI 0.45 Krea 2 Raw transformer."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import lru_cache, partial
from importlib import metadata
from threading import Lock
from types import FunctionType, MethodType, SimpleNamespace
from weakref import WeakKeyDictionary, ref

import torch
import torch.nn.functional as F
from comfy import ops
from comfy.ldm.krea2 import model as krea_model
from . import krea_cutlass, krea_injection, krea_lora, krea_swiglu_quant
from .krea_swiglu_quant import device_fault as _device_fault

try:
    from comfy_kitchen.backends.cuda import int8_linear as _native_int8_linear
    from comfy_kitchen.backends.cuda import _int4_linear_via_int8_values as _native_int8_values
    if not (isinstance(_native_int8_values, FunctionType)
            and _native_int8_values.__globals__.get("__name__") == "comfy_kitchen.backends.cuda"
            and _native_int8_values.__code__.co_name == "_int4_linear_via_int8_values"):
        _native_int8_values = None
except (ImportError, OSError):
    _native_int8_linear = _native_int8_values = None


FEATURES = ("pointwise", "qk_rope", "gqa_sage", "shared_quant_attn", "shared_quant_mlp",
            "swiglu_quant", "output_epilogue", "autotune_cutlass_tile", "lora_addmm", "swiglu_rank")
INJECTION_KEY = "krea2_fastpath.forwards"
WRAPPER_KEY = "krea2_fastpath.stats"
_native_children = ContextVar("krea2_native_children", default=False)


def _native_forward(cls):
    fn = cls.forward
    # A custom node may already have wrapped the class before this node loaded.
    if (isinstance(fn, FunctionType) and fn.__globals__.get("__name__") == cls.__module__
            and fn.__code__.co_name == "forward"
            and getattr(fn.__code__, "co_qualname", fn.__qualname__) == f"{cls.__qualname__}.forward"):
        return fn
    return None


_native_forwards = {cls: _native_forward(cls) for cls in (
    torch.nn.Linear, krea_model.SingleStreamBlock, krea_model.Attention, krea_model.SwiGLU,
    krea_model.RMSNorm, krea_model.QKNorm, krea_model.DoubleSharedModulation)}
# Each factory invocation creates fresh functions from these same native code objects.
_linear_template = ops.mixed_precision_ops().Linear
_linear_methods = {name: getattr(_linear_template, name)
                   for name in ("forward", "_forward", "forward_comfy_cast_weights")}


@lru_cache(None)
def _kitchen():
    try:
        import comfy_kitchen
        return comfy_kitchen
    except (ImportError, OSError):
        return None


@lru_cache(None)
def _sage22():
    try:
        return metadata.version("sageattention").split(".")[:2] == ["2", "2"]
    except metadata.PackageNotFoundError:
        return False


def _device_ok(x):
    return x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)


def _eligible(module, x):
    from comfy import model_management
    return (not torch.is_grad_enabled() and not model_management.in_training
            and not module.training and not _native_children.get() and _device_ok(x))


def _hooked(module):
    hooks = torch.nn.modules.module
    return (module._forward_hooks or module._forward_pre_hooks or
            hooks._global_forward_hooks or hooks._global_forward_pre_hooks)


def _plain(module, cls):
    forward = module.forward
    return (type(module) is cls and isinstance(forward, MethodType) and forward.__func__ is _native_forwards[cls]
            and getattr(forward, "__self__", None) is module
            and not _hooked(module) and not getattr(module, "_compiled_call_impl", None))


def _patched_options(options):
    return any(options.get(k) for k in ("patches", "patches_replace", "reference_image_num_tokens"))


def _rms_weight(norm, x):
    from comfy.model_management import cast_to
    return cast_to(norm.scale, dtype=torch.float32, device=x.device) + 1


def _fused_kernel(name, **kwargs):
    ck = _kitchen()
    if not callable(getattr(ck, name, None)):
        return None
    from comfy_kitchen.exceptions import BackendError
    try:
        # Dispatch once. An eager recomposition would count as a spurious hit.
        backend = ck.registry.get_capable_backend(name, kwargs)
        if backend != "eager":
            return ck.registry.get_implementation(name, backend=backend)(**kwargs)
    except (BackendError, NotImplementedError):
        pass
    return None


def _adaln_scale(norm, x, scale):
    gain = _rms_weight(norm, x) * (1 + scale.float())
    encoded = (gain - 1).to(x.dtype)
    # Kitchen CUDA supplies one dtype code for x, scale and shift. Reject
    # overflow (FP16) or exact collapse of a nonzero gain to zero.
    restored = encoded.float() + 1
    unsafe = ~torch.isfinite(encoded) | ((gain != 0) & (restored == 0))
    return encoded, unsafe


def _weight_spec(w, width):
    from comfy.ops import QuantizedTensor
    if not isinstance(w, QuantizedTensor) or w._layout_cls != "TensorWiseINT8Layout":
        return None
    p, data = w._params, w._qdata
    if (p.transposed or not p.is_weight or data.ndim != 2 or data.shape[1] != width
            or data.dtype != torch.int8 or p.scale.numel() not in (1, data.shape[0])):
        return None
    return (p.convrot, p.convrot_groupsize)


def _linear_spec(layer, width, *, base_forward=None, vbar_patch=False, native_weight=False):
    from comfy import ops
    cls = type(layer)
    # The generated MixedPrecisionOps.Linear is a closure-local class. A subclass
    # or replaced forward/cast implementation can own extra math (e.g. LoRA).
    if (not isinstance(layer, ops.MixedPrecisionOp) or cls.__module__ != ops.__name__
            or cls.__qualname__ != "mixed_precision_ops.<locals>.MixedPrecisionOps.Linear"
            or _hooked(layer) or getattr(layer, "_compiled_call_impl", None) or layer.training
            or any(name in vars(layer) for name in _linear_methods if name != "forward" or base_forward is None)
            or layer.quant_format != "int8_tensorwise" or layer.layout_type != "TensorWiseINT8Layout"
            or layer._full_precision_mm or (layer.weight_function and not native_weight) or layer.bias_function
            or (base_forward is None and getattr(layer, "comfy_force_forward", False))
            or getattr(layer, "comfy_force_cast_weights", False)
            or (not vbar_patch and getattr(layer, "weight_lowvram_function", None) is not None)
            or any(getattr(layer, name, None) is not None for name in
                   ("input_scale", "pre_quant_scale", "bias_lowvram_function"))):
        return None
    for name, native in _linear_methods.items():
        method = base_forward if name == "forward" and base_forward is not None else getattr(layer, name)
        fn = getattr(method, "__func__", None)
        if (getattr(method, "__self__", None) is not layer or not isinstance(fn, FunctionType)
                or fn.__code__ is not native.__code__ or fn.__globals__ is not native.__globals__):
            return None
    return _weight_spec(layer.weight, width)


def _lora_plan(layer, x):
    if not isinstance(layer, ops.MixedPrecisionOp):
        return None, ()
    low = getattr(layer, "weight_lowvram_function", None)
    vbar = (low is not None and hasattr(layer, "_v") and layer.weight.device != x.device
            and x.device.type != "cpu" and krea_lora.standard_lowvram(low))
    if not vbar and not getattr(layer, "comfy_force_forward", False):
        return None, ()
    chain = krea_lora.chain(layer, x)
    if chain is None:
        return None, ()
    base, deltas = chain
    if x.dtype == torch.bfloat16 and any(scale == 0 for _, _, scale in deltas):
        # An installed alpha=0 may still produce inf * 0. Let that exceptional
        # hook run natively; every admitted BF16 fusion remains a single addmm_.
        return None, ()
    spec = _linear_spec(layer, x.shape[-1], base_forward=base, vbar_patch=vbar)
    return spec, deltas


def _native_lora_layer(layer, x):
    # These stock adapter paths may participate as opaque calls in an ordered
    # walk. Even an instance override buried inside an adapter can mutate x.
    if not isinstance(layer, ops.MixedPrecisionOp):
        return False
    funcs = layer.weight_function
    legacy = len(funcs) == 1 and krea_lora.standard_lowvram(funcs[0])
    if not (legacy or getattr(layer, "comfy_force_forward", False)):
        return False
    chain = krea_lora.chain(layer, x, allow_unsupported=True)
    return chain is not None and _linear_spec(
        layer, x.shape[-1], base_forward=chain[0], native_weight=legacy) is not None


class _SingleQuantGroup(list):
    """One INT8 projection succeeded, so there was no shared-quant hit."""


def _quant_backend(x, spec, weight, bias, *, allow_sm86=False, residual=None, residual_scale=None):
    ck = _kitchen()
    devices = ((8, 6), (8, 9)) if allow_sm86 else ((8, 9),)
    if ck is None or torch.cuda.get_device_capability(x.device) not in devices:
        return None
    # This release exposes a prequantized INT8 GEMM inside the packed INT4
    # fallback. Its actual operands are ordinary signed INT8 rows, without unpacking.
    registry = getattr(ck, "registry", None)
    if registry is None:
        return None
    from comfy_kitchen.exceptions import BackendError
    rotate, group = spec
    operands = dict(x=x, weight=weight._qdata, weight_scale=weight._params.scale,
                    bias=bias, out_dtype=x.dtype, convrot=rotate, convrot_groupsize=group,
                    input_act=None, input_act_weight=None, input_act_eps=0.0,
                    residual=residual, residual_scale=residual_scale)
    try:
        if registry.get_capable_backend("int8_linear", operands) != "cuda":
            return None
        from comfy_kitchen.backends import cuda
        if (_native_int8_linear is None
                or registry.get_implementation("int8_linear", backend="cuda") is not _native_int8_linear):
            return None
    except (BackendError, ImportError, OSError):
        return None
    if _native_int8_values is None or getattr(cuda, "_int4_linear_via_int8_values", None) is not _native_int8_values:
        return None
    if not rotate:
        return cuda if callable(getattr(cuda, "quantize_int8_rowwise", None)) else None
    width = x.shape[-1]
    if (group == 256 and width % group == 0 and width <= getattr(cuda, "_CONVROT_FUSED_MAX_K", 0)
            and callable(getattr(cuda, "quantize_int8_rowwise_convrot64", None))
            and callable(getattr(cuda, "_convrot_fused_shared_memory_fits", None))
            and cuda._convrot_fused_shared_memory_fits(x.reshape(-1, width), width, group)):
        return cuda
    return None


def _with_globals(fn, **overrides):
    # Call the installed Comfy implementation with call-local dependencies.
    # Other threads continue to use Comfy's original functions and VBAR module.
    bound = FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__,
                         fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


_vbar_locks = WeakKeyDictionary()
_vbar_registry_lock = Lock()


def _cast_context(layer, x):
    if hasattr(layer, "_v") and x.device.type != "cpu" and layer.weight.device != x.device:
        return _locked_vbar_context(layer, x)
    return _acquire_cast(layer, x, vbar_cast=False)


@contextmanager
def _locked_vbar_context(layer, x):
    # The prefetch marker is temporary even inside an owned cast. Inspect it
    # only after the previous consumer has handed its stream back to Comfy.
    with _vbar_registry_lock:
        lock = _vbar_locks.get(layer)
        if lock is None:
            lock = _vbar_locks[layer] = Lock()
    with lock, _acquire_cast(layer, x, vbar_cast=True) as weights:
        yield weights


def _acquire_cast(layer, x, *, vbar_cast):
    borrowed = hasattr(layer, "_prefetch")
    if borrowed and layer._prefetch.get("_krea_failed"):
        raise RuntimeError("Failed VBAR transfer must be released by its prefetch owner before retry")
    pinned = False
    prepared = ()
    kwargs = dict(input=None, dtype=layer.weight.dtype, device=x.device, bias_dtype=x.dtype,
                  offloadable=True, compute_dtype=x.dtype, want_requant=True)
    try:
        if borrowed or not vbar_cast:
            return ops.CastBiasWeightContext(layer, **kwargs)

        prepared = tuple((fn, getattr(fn, "prepared_patches", None))
                         for fn in (getattr(layer, "weight_lowvram_function", None),
                                    getattr(layer, "bias_lowvram_function", None)) if fn is not None)
        vbar = ops.comfy_aimdo.model_vbar
        def fault(allocation):
            nonlocal pinned
            signature = vbar.vbar_fault(allocation)
            pinned = signature is not None
            return signature

        # The single-layer cast faults only layer._v. Capture ownership at that
        # call, before even signature comparison or destination allocation can fail.
        tracked_vbar = SimpleNamespace(**vars(vbar))
        tracked_vbar.vbar_fault = fault
        aimdo = SimpleNamespace(**vars(ops.comfy_aimdo))
        aimdo.model_vbar = tracked_vbar
        prefetch = _with_globals(ops.cast_modules_with_vbar, comfy_aimdo=aimdo)
        cast = _with_globals(ops.cast_bias_weight, cast_modules_with_vbar=prefetch)
        context = ops.CastBiasWeightContext()
        context.slf = layer
        context.state = cast(layer, **kwargs)
        return context
    except BaseException:
        if borrowed:
            # A partial post-cast can already have overwritten weight bytes.
            # Keep the queue's signature (and pin) for its normal cleanup.
            layer._v_signature = None
            layer._prefetch["_krea_failed"] = True
            layer._prefetch["resident"] = False
        elif vbar_cast or hasattr(layer, "_prefetch"):
            pinned = pinned or getattr(layer, "_prefetch", {}).get("signature") is not None
            try:
                with ExitStack() as cleanup:
                    for fn, before in prepared:
                        if pinned or hasattr(layer, "_prefetch") or getattr(fn, "prepared_patches", None) is not before:
                            cleanup.callback(fn.clear_prepared)
                    if x.is_cuda:
                        torch.cuda.synchronize(x.device)  # failed acquisition did not return its stream
            finally:
                layer._v_signature = None
                if hasattr(layer, "_prefetch"):
                    del layer._prefetch
                if pinned:
                    ops.uncast_bias_weight(layer, None, None, (None, x.device, None))
        raise


def _kernel_refusal(exc):
    return not _device_fault(exc) and (isinstance(exc, NotImplementedError) or any(
        word in str(exc).lower() for word in
        ("not implemented", "not supported", "unsupported", "no kernel image", "no backend can handle")))


def _prequant_gemm(backend, q, w, rows, scale, bias, dtype, tune_record=None):
    if tune_record is not None:
        out = None
        if bias is None and not torch.is_autocast_enabled(q.device.type):
            try:
                out = krea_cutlass.tuned_gemm(backend, q, w, rows, scale, dtype)
            except (TypeError, NotImplementedError):
                pass  # optional ABI unavailable
            except RuntimeError as exc:
                if not _kernel_refusal(exc):
                    raise
        tune_record("autotune_cutlass_tile", out is not None)
        if out is not None:
            return out
    with krea_cutlass.device_scope(q):
        return _native_int8_values(
            *krea_cutlass.gemm_operands(q, w, rows, scale),
            krea_cutlass.aligned(bias) if bias is not None else None, dtype)


def _ordered_projections(x, layers, specs, project):
    outputs = []
    shared = False
    i = 0
    while i < len(layers):
        if specs[i] is None:
            outputs.append(layers[i](x))
            i += 1
            continue
        j = i + 1
        while j < len(layers) and specs[j] == specs[i]:
            j += 1
        group = project(i, j)
        if group is None:
            outputs.extend(layer(x) for layer in layers[i:j])
        else:
            outputs.extend(group)
            shared |= j - i > 1
        i = j
    return outputs if shared else _SingleQuantGroup(outputs)


def _shared_linears(x, layers, tune_record=None, *, lora=False, lora_record=None, split=True):
    """Use bounded weight residency, including normal offload stream hand-back."""
    from comfy import ops
    if torch.is_autocast_enabled(x.device.type) or isinstance(x, ops.QuantizedTensor) or x.numel() == 0:
        return None
    width = x.shape[-1]
    specs = [_linear_spec(layer, width) for layer in layers]
    plans = None
    mismatch = specs[0] is None or any(spec != specs[0] for spec in specs)
    if mismatch:
        if not lora or None not in specs:
            return None
        plans = {}
        if x.stride(-1) != 1 and not torch.is_inference_mode_enabled():
            # aten.linear can decompose to a different QuantizedTensor op for a
            # strided last dimension outside inference mode (observed on CPU).
            return None
        for i, layer in enumerate(layers):
            if specs[i] is None:
                specs[i], plans[i] = _lora_plan(layer, x)
                if specs[i] is None:
                    if lora_record and getattr(layer, "comfy_force_forward", False):
                        lora_record("lora_addmm", False)
                    if not split or not _native_lora_layer(layer, x):
                        return None
        if specs[0] is None or any(spec != specs[0] for spec in specs):
            if not split or not any(spec is not None for spec in specs):
                return None
            def project(i, j):
                return _shared_linears(x, layers[i:j], tune_record, lora=True, lora_record=lora_record, split=False)
            return _ordered_projections(x, layers, specs, project)
    rotate, group = specs[0]
    x = x.contiguous()  # match Kitchen's native tensorwise INT8 dispatch
    ops.run_every_op()
    outputs = []
    for i, layer in enumerate(layers):
        with _cast_context(layer, x) as (w, bias), krea_cutlass.device_scope(x):
            if _weight_spec(w, width) != specs[0] or w._qdata.device != x.device:
                return None
            backend = _quant_backend(x, specs[0], w, bias, allow_sm86=tune_record is not None)
            if backend is None:
                return None
            scale = w._params.scale.reshape(-1).expand(w.shape[0])
            # A capability fallback is safe only inside the acquired context.
            # In particular, never turn a cast/uncast failure into a native retry.
            try:
                if not outputs:
                    flat = x.view(-1, width)
                    if rotate:
                        q, rows = backend.quantize_int8_rowwise_convrot64(flat, group)
                    else:
                        q, rows = backend.quantize_int8_rowwise(flat)
                out = _prequant_gemm(backend, q, w._qdata.contiguous(), rows, scale, bias, x.dtype, tune_record)
                if plans and plans.get(i):
                    krea_lora.add_deltas(out, flat, plans[i])
            except RuntimeError as exc:
                if _kernel_refusal(exc):
                    return None
                raise
            outputs.append(out.reshape(*x.shape[:-1], w.shape[0]))
        del w, bias, scale
    if lora_record and plans:
        for deltas in plans.values():
            for _ in deltas:
                lora_record("lora_addmm", True)
    return outputs


def _attention_backend(module, options):
    """Recognize the exact ModelPatcher adapter, leaving arbitrary overrides opaque."""
    from comfy.ldm.krea2 import model as krea
    from comfy.model_patcher import ModelPatcher
    default = krea.optimized_attention_masked
    if getattr(default, "__module__", None) != "comfy.ldm.modules.attention":
        return None
    override = options.get("optimized_attention_override")
    if override is None:
        return module.comfy_attention.function or default
    if (getattr(override, "static_dense_backend", False)
            and getattr(override, "__code__", None) in ModelPatcher.set_model_optimized_attention.__code__.co_consts
            and override.__code__.co_freevars == ("optimized_attention",)
            and not getattr(override, "container_function", None)):
        return override.__closure__[0].cell_contents
    return None


def _sage_geometry(q, k, v):
    # Sage 2.2 pad_qkv pads to 64, 128 or 256 and crops its result.
    return (_device_ok(q) and q.shape[1] == 48 and k.shape[1] == v.shape[1] == 12
            and 0 < q.shape[-1] == k.shape[-1] == v.shape[-1] <= 256 and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype and all(t.stride(-1) == 1 for t in (q, k, v))
            and torch.cuda.get_device_capability(q.device) == (8, 9))


def _residual_ok(x, n, residual):
    if residual is None:
        return False
    r, gate, addcmul = residual
    return (addcmul and x.dtype == torch.bfloat16 and r.shape == (*x.shape[:-1], n) and r.is_contiguous() and r.data_ptr() % 16 == 0
            and r.device == gate.device == x.device and r.dtype == gate.dtype == x.dtype
            and gate.ndim <= r.ndim and gate.shape[-1:] == (n,) and gate.numel() == n)


def _add_residual(out, residual):
    if residual is None:
        return out
    r, gate, addcmul = residual
    return torch.addcmul(r, gate, out) if addcmul and out.dtype != torch.float16 else r + gate * out


def _finish_projection(out, residual):
    """The authorized GEMM produced fresh storage. Preserve FP16 multiply overflow."""
    if residual is not None and residual[2]:
        r, gate, _ = residual
        if (r.shape == out.shape and r.dtype == gate.dtype == out.dtype
                and r.device == gate.device == out.device
                and torch.broadcast_shapes(gate.shape, out.shape) == out.shape):
            if out.dtype == torch.float16:
                out.mul_(gate).add_(r)
            else:
                torch.addcmul(r, gate, out, out=out)
            return out, True
    return _add_residual(out, residual), False


class FastPath:
    def __init__(self, pointwise, qk, sage, quant, debug, swiglu_quant=False, epilogue=False, tune=False,
                 lora=True):
        self.pointwise, self.qk, self.sage, self.quant = pointwise, qk, sage, quant
        self.swiglu_quant, self.epilogue, self.tune = swiglu_quant, epilogue, tune
        self.lora = lora
        self.stats = ContextVar("krea2_counts", default=None) if debug else None
        self.groups = WeakKeyDictionary()
        self.installed = WeakKeyDictionary()
        self.live_lora = WeakKeyDictionary()

    def inject(self, patcher):
        try:
            self._install(patcher)
        except BaseException:
            self.eject(patcher)
            raise

    def _install(self, patcher):
        from comfy.ldm.krea2 import model as krea
        dm = patcher.model.diffusion_model
        installed = self.installed.setdefault(patcher, [])
        attn = self.qk or self.sage or self.quant or self.epilogue or self.tune
        mlp = self.quant or self.swiglu_quant or self.epilogue or self.tune
        if not isinstance(dm, krea.SingleStreamDiT):
            return
        for i, block in enumerate(dm.blocks):
            base = f"diffusion_model.blocks.{i}"
            if type(block) is not krea.SingleStreamBlock:
                continue
            for path, module, cls, method, enabled, projections in (
                (base, block, krea.SingleStreamBlock, self.block, self.pointwise or attn or mlp, ()),
                (base + ".attn", block.attn, krea.Attention, self.attention, attn, ("wq", "wk", "wv", "gate")),
                (base + ".mlp", block.mlp, krea.SwiGLU, self.swiglu, mlp, ("gate", "up")),
            ):
                if not enabled or type(module) is not cls:
                    continue
                # Object patches have already been applied to this backing model.
                # Leave local forwards and replacement subtrees to their owners.
                if any(path == p or path.startswith(p + ".") for p in patcher.object_patches):
                    continue
                original = vars(module).get("forward")
                if "forward" in vars(module):
                    # Comfy also shallow-copies third-party object patches to a
                    # delegate. Rebind an explicitly supplied module method only
                    # when that copy would otherwise execute on a foreign block.
                    if (not isinstance(original, MethodType) or original.__self__ is module
                            or type(original.__self__) is not cls
                            or original is not patcher.object_patches.get(path + ".forward")):
                        continue
                    module.forward = MethodType(original.__func__, module)
                    installed.append((ref(module), ref(module.forward), ref(original)))
                    continue
                if cls.forward is not _native_forwards[cls]:
                    continue
                module.forward = MethodType(method, module)
                installed.append((ref(module), ref(module.forward), None))
                if projections:
                    def keys(names):
                        return tuple(f"{path}.{name}{suffix}" for name in names
                                     for suffix in ("", ".weight", ".bias", ".forward"))
                    output = "wo" if module is block.attn else "down"
                    self.groups[module] = (ref(patcher), keys(projections), keys((output,)))

    def schedule_eject(self, patcher):
        krea_injection.defer(patcher, self.eject)

    def finish_install(self, patcher):
        for module_ref, _, _ in self.installed.get(patcher, ()):
            module = module_ref()
            if module in self.groups:
                self.live_lora[module] = self.lora and any(
                    getattr(layer, "comfy_force_forward", False)
                    or getattr(layer, "weight_lowvram_function", None) is not None
                    or any(krea_lora.standard_lowvram(fn) for fn in getattr(layer, "weight_function", ()))
                    for layer in module.children())

    def eject(self, patcher):
        records = self.installed.get(patcher, [])
        for i in reversed(range(len(records))):
            module_ref, installed_ref, original_ref = records[i]
            module = module_ref()
            if module is None:
                del records[i]
                continue
            forward = installed_ref()
            if forward is not None:
                if vars(module).get("forward") is not forward:
                    continue  # Still underneath another owner. Keep its removal record.
                original = original_ref() if original_ref is not None else None
                if original is None:
                    del module.forward
                else:
                    module.forward = original
            self.groups.pop(module, None)
            self.live_lora.pop(module, None)
            del records[i]
        if not records:
            self.installed.pop(patcher, None)

    def owned(self, module, output=False, index=None):
        # A downstream clone may have baked LoRA weights into a resident INT8
        # parameter. Such a layer has no forward hook or low-VRAM patch function.
        if module in self.groups:
            owner_ref, inputs, outputs = self.groups[module]
            keys = outputs if output else inputs
            if index is not None:
                keys = keys[4 * index:4 * (index + 1)]
            owner = owner_ref()
            active = getattr(getattr(owner, "model", None), "current_patcher", None) or owner
            if active is None or active.current_hooks is not None:
                return False
            if any(key in active.weight_wrapper_patches or key in active.object_patches
                   or (key in active.patches and not (self.lora and key.endswith(".weight")
                       and krea_lora.standard_patches(active.patches[key])))
                   for key in keys):
                return False
        return True

    def project(self, module, x, layers, *, split=True):
        if self.owned(module):
            return self.shared(x, layers, lora=self.live_lora.get(module, self.lora), split=split)
        return None

    def shared(self, x, layers, *, lora=True, split=False):
        return _shared_linears(x, layers, self.record if self.tune else None, lora=lora, split=split,
                               lora_record=self.record if self.stats is not None else None)

    def mixed_lora_layers(self, module, x, layers):
        """Locate safe islands around foreign projections, after whole-group refusal."""
        if (not self.live_lora.get(module, self.lora) or type(x) is not torch.Tensor or torch.is_autocast_enabled(x.device.type)
                or (x.stride(-1) != 1 and not torch.is_inference_mode_enabled())):
            return None
        safe = []
        has_lora = False
        for i, layer in enumerate(layers):
            spec = _linear_spec(layer, x.shape[-1])
            if spec is None:
                spec, deltas = _lora_plan(layer, x)
                has_lora |= spec is not None or _native_lora_layer(layer, x)
            safe.append(spec if self.owned(module, index=i) else None)
        return safe if has_lora and any(spec is not None for spec in safe) else None

    def mixed_projections(self, module, x, layers, safe):
        # A hook can mutate x. Start a new quantization after every opaque call.
        def project(i, j):
            if all(self.owned(module, index=k) for k in range(i, j)):
                return self.shared(x, layers[i:j])
        return _ordered_projections(x, layers, safe, project)

    def try_output(self, module, layer, x, up, residual):
        """Resolve this receiver's effective output weight; the cast owns any VBAR pin."""
        from comfy import ops
        width = x.shape[-1]
        if (not _eligible(layer, x) or type(x) is not torch.Tensor or not x.is_contiguous()
                or torch.is_autocast_enabled(x.device.type) or x.numel() == 0
                or (up is not None and (type(up) is not torch.Tensor or not up.is_contiguous()
                    or up.device != x.device or up.dtype != x.dtype or up.shape != x.shape))
                or width % 256 or not self.owned(module, output=True)):
            return None, False, False
        spec = _linear_spec(layer, width)
        deltas = ()
        if spec is None and self.live_lora.get(module, self.lora):
            spec, deltas = _lora_plan(layer, x)
            if spec is None and getattr(layer, "comfy_force_forward", False):
                self.record("lora_addmm", False)
        if spec != (True, 256):
            return None, False, False
        produce = up is not None and self.swiglu_quant and krea_swiglu_quant.compatible(x, up)
        epi = not deltas and _residual_ok(x, layer.out_features, residual)
        fp16_gate = x.dtype == torch.float16 and residual is not None and residual[2]
        if not (produce or epi or self.tune or deltas or fp16_gate):
            return None, False, False
        ops.run_every_op()
        with _cast_context(layer, x) as (w, bias), krea_cutlass.device_scope(x):
            if (_weight_spec(w, width) != (True, 256) or w._qdata.device != x.device
                    or w.shape[0] != layer.out_features):
                return None, False, False
            extra = (dict(residual=residual[0].view(-1, w.shape[0]), residual_scale=residual[1].reshape(-1))
                     if epi else {})
            backend = _quant_backend(x, (True, 256), w, bias, allow_sm86=True, **extra)
            if backend is None or not (produce or epi or deltas or fp16_gate or (self.tune and x.dtype == torch.bfloat16 and bias is None and
                    callable(getattr(getattr(backend, "_C", None), "cutlass_int8_dequant_config", None)))):
                return None, False, False
            try:
                if produce:
                    pair = krea_swiglu_quant.fused_swiglu_quant(x, up)
                    if pair is None:
                        return None, False, False
                    q, rows = pair
                    del pair
                else:
                    y = x if up is None else F.silu(x).mul_(up)
                    q, rows = backend.quantize_int8_rowwise_convrot64(y.view(-1, width), 256)
                    if not deltas:
                        del y
                data = w._qdata.contiguous()
                scale = w._params.scale.reshape(-1).expand(w.shape[0])
                shape = (*x.shape[:-1], w.shape[0])
                if epi:
                    r, gate, _ = residual
                    try:
                        out = krea_cutlass.residual_gemm(backend, q, data, rows, scale, bias,
                                                         r.view(-1, w.shape[0]), gate)
                    except TypeError:
                        out = None  # older binding
                    if out is not None:
                        return out.view(shape), produce, True
                out = _prequant_gemm(backend, q, data, rows, scale, bias, x.dtype,
                                     self.record if self.tune and not epi else None)
                del q, rows
                if deltas:
                    krea_lora.add_deltas(out, x if produce else y, deltas, swiglu_up=up if produce else None,
                                         record=self.record if self.stats is not None else None)
                    if self.stats is not None:
                        for _ in deltas:
                            self.record("lora_addmm", True)
                if deltas or fp16_gate:
                    out, gated = _finish_projection(out.view(shape), residual)
                    return out, produce, gated
                return _add_residual(out.view(shape), residual), produce, False
            except RuntimeError as exc:
                if _kernel_refusal(exc):
                    return None, False, False
                raise

    def output(self, module, layer, x, up=None, residual=None):
        result, produced, fused = self.try_output(module, layer, x, up, residual)
        if self.swiglu_quant and up is not None:
            self.record("swiglu_quant", produced)
        if residual is not None:
            self.record("output_epilogue", fused)
        if result is None:
            y = x if up is None else F.silu(x).mul_(up)
            return _add_residual(layer(y), residual)
        return result

    def residual_call(self, module, method, residual, *args, **kwargs):
        # Hand the residual only to the exact injected method on this instance.
        # A later wrapper/compiled call or a hook must see ordinary child output.
        fwd = module.forward
        if (self.epilogue and getattr(fwd, "__self__", None) is module
                and getattr(fwd, "__func__", None) == method and not _hooked(module)
                and not getattr(module, "_compiled_call_impl", None)):
            return module(*args, **kwargs, _residual=residual)
        if self.epilogue:
            self.record("output_epilogue", False)
        return _add_residual(module(*args, **kwargs), residual)

    def record(self, name, hit):
        if self.stats is not None:
            counts = self.stats.get()
            if counts is not None:
                counts[name, hit] += 1

    def sample(self, executor, *args, **kwargs):
        counts = Counter()
        token = self.stats.set(counts)
        try:
            return executor(*args, **kwargs)
        finally:
            self.stats.reset(token)
            fields = (f"{f}={counts[f, True]}/{counts[f, False]}" for f in FEATURES)
            print("[Krea2FastPath] " + " ".join(fields), flush=True)

    def block(self, module, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None):
        from comfy.ldm.krea2 import model as krea
        options = transformer_options or {}
        native = partial(type(module).forward, module, x, vec, freqs, mask, timestep_zero_index, options)
        if (timestep_zero_index is not None or _patched_options(options)
                or any(_hooked(m) for m in (module, module.mod, module.prenorm, module.postnorm,
                                             module.attn, module.mlp))
                or x.ndim != 3 or vec.shape != (x.shape[0], 1, 6*x.shape[-1])):
            if self.pointwise:
                self.record("pointwise", False)
            token = _native_children.set(True)
            try:
                return native()
            finally:
                _native_children.reset(token)
        if self.epilogue and not self.pointwise and _eligible(module, x):
            a, b, g, c, d, h = module.mod(vec)
            pre = (1 + a) * module.prenorm(x) + b
            x = self.residual_call(module.attn, self.attention, (x, g, False), pre, freqs, mask,
                                   transformer_options=options)
            post = (1 + c) * module.postnorm(x) + d
            return self.residual_call(module.mlp, self.swiglu, (x, h, False), post)
        if not self.pointwise:
            return native()
        if (not _eligible(module, x) or vec.dtype != x.dtype or vec.device != x.device
                or not _plain(module.mod, krea.DoubleSharedModulation)
                or not all(_plain(norm, krea.RMSNorm) for norm in (module.prenorm, module.postnorm))
                or _kitchen() is None):
            self.record("pointwise", False)
            return native()
        a, b, g, c, d, h = module.mod(vec)
        if x.is_cuda and x.dtype == torch.bfloat16:
            # BF16 shares FP32 exponent range (no FP16 overflow). Match upstream
            # ComfyUI MOSS modulated_rms_norm directly with zero host sync so all
            # real Krea blocks stay fused and CUDA Graph capture remains valid.
            pre_scale = (_rms_weight(module.prenorm, x) * (1 + a.float()) - 1).to(x.dtype)
            post_scale = (_rms_weight(module.postnorm, x) * (1 + c.float()) - 1).to(x.dtype)
        else:
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    if torch.cuda.is_current_stream_capturing():
                        self.record("pointwise", False)
                        return native()
            pre_scale, pre_unsafe = _adaln_scale(module.prenorm, x, a)
            post_scale, post_unsafe = _adaln_scale(module.postnorm, x, c)
            if (pre_unsafe | post_unsafe).any():
                self.record("pointwise", False)
                return native()
        pre = _fused_kernel("rms_adaln", x=x, scale=pre_scale, shift=b, eps=module.prenorm.eps)
        if pre is None:
            self.record("pointwise", False)
            return native()
        x = self.residual_call(module.attn, self.attention, (x, g, True), pre, freqs, mask,
                               transformer_options=options)
        del pre
        post = _fused_kernel("rms_adaln", x=x, scale=post_scale, shift=d, eps=module.postnorm.eps)
        self.record("pointwise", post is not None)
        if post is None:
            return x + h * module.mlp((1 + c) * module.postnorm(x) + d)
        return self.residual_call(module.mlp, self.swiglu, (x, h, True), post)

    def attention(self, module, x, freqs=None, mask=None, transformer_options=None, _residual=None):
        from comfy.ldm.krea2 import model as krea
        from comfy.ldm.modules import attention as dense
        options = transformer_options or {}
        backend = None
        norm = module.qknorm
        if (_eligible(module, x) and not _patched_options(options) and not _hooked(module)
                and _plain(norm, krea.QKNorm) and _plain(norm.qnorm, krea.RMSNorm)
                and _plain(norm.knorm, krea.RMSNorm)):
            backend = _attention_backend(module, options)
        if getattr(backend, "__module__", None) != dense.__name__:
            for name, enabled in (("qk_rope", self.qk), ("gqa_sage", self.sage), ("shared_quant_attn", self.quant)):
                if enabled:
                    self.record(name, False)
            if _residual is not None:
                self.record("output_epilogue", False)
            return _add_residual(type(module).forward(module, x, freqs, mask, options), _residual)
        layers = (module.wq, module.wk, module.wv, module.gate)
        projections = self.project(module, x, layers) if self.quant else None
        if self.quant:
            if projections is None:
                safe = self.mixed_lora_layers(module, x, layers)
                if safe is not None:
                    projections = self.mixed_projections(module, x, layers, safe)
            self.record("shared_quant_attn", projections is not None and not isinstance(projections, _SingleQuantGroup))
        q, k, v, gate = projections or (layer(x) for layer in layers)
        del projections
        def heads(t, n):
            return t.reshape(*t.shape[:2], n, -1).transpose(1, 2)
        q, k, v = heads(q, module.heads), heads(k, module.kvheads), heads(v, module.kvheads)
        rotated = None
        if self.qk and freqs is not None and norm.qnorm.eps == norm.knorm.eps:
            rotated = _fused_kernel("rms_rope", q=q, k=k, freqs_cis=freqs,
                                    q_scale=_rms_weight(norm.qnorm, q), k_scale=_rms_weight(norm.knorm, k),
                                    epsilon=norm.qnorm.eps)
        if self.qk:
            self.record("qk_rope", rotated is not None)
        if rotated is None:
            q, k = norm(q, k)
            if freqs is not None:
                q, k = krea.apply_rope(q, k, freqs)
        else:
            q, k = rotated
            del rotated
        out = None
        if (self.sage and mask is None and backend is dense.attention_sage
                and getattr(dense, "sageattn", None) is not None and _sage22() and _sage_geometry(q, k, v)):
            try:
                compact = dense.sageattn(q, k, v, is_causal=False, tensor_layout="HND", sm_scale=None, smooth_k=False)
            except torch.OutOfMemoryError:
                raise
            except (TypeError, NotImplementedError):
                pass
            except (ValueError, RuntimeError) as exc:
                reason = str(exc).lower().replace("_", " ").replace("-", " ")
                if _device_fault(exc) or not (any(s in reason for s in ("gqa", "head dim", "headdim", "grouped query"))
                        and any(s in reason for s in ("not supported", "unsupported", "only supports", "not implemented"))):
                    raise
            else:
                out = compact.transpose(1, 2).reshape_as(gate)
                del compact
        if self.sage:
            self.record("gqa_sage", out is not None)
        if out is None:
            kwargs = {"enable_gqa": True} if q.shape[1] != k.shape[1] else {}
            retry = (q, k, v) if kwargs and module.comfy_attention.function is not None else None
            q, k, v = map(krea.AttentionTensorContainer, (q, k, v))
            kwargs.update(mask=mask, skip_reshape=True, preferred_attention=module.comfy_attention,
                          transformer_options=options)
            try:
                out = krea.optimized_attention_masked(q, k, v, module.heads, **kwargs)
            except (TypeError, NotImplementedError, RuntimeError) as exc:
                reason = str(exc).lower()
                if (retry is None or _device_fault(exc) or "gqa" not in reason or not (isinstance(exc, NotImplementedError) or
                        any(s in reason for s in ("unexpected keyword", "unsupported", "not supported")))):
                    raise
                from comfy.ops import repeat_kv_for_gqa
                q, k, v = retry
                k, v = repeat_kv_for_gqa(k, v, q.shape[1], 1)
                del kwargs["enable_gqa"]
                q, k, v = map(krea.AttentionTensorContainer, (q, k, v))
                out = krea.optimized_attention_masked(q, k, v, module.heads, **kwargs)
            del retry
        del q, k, v
        y = out * gate.sigmoid()
        if self.tune or _residual is not None:
            return self.output(module, module.wo, y, residual=_residual)
        return module.wo(y)

    def swiglu(self, module, x, _residual=None):
        eligible = _eligible(module, x) and not _hooked(module)
        pair = self.project(module, x, (module.gate, module.up), split=False) if self.quant and eligible else None
        if self.quant:
            self.record("shared_quant_mlp", pair is not None and not isinstance(pair, _SingleQuantGroup))
        if eligible and self.quant and pair is None:
            layers = (module.gate, module.up)
            mixed = self.mixed_lora_layers(module, x, layers)
            if mixed is not None:
                # With an opaque hook, preserve the native SiLU-before-up order.
                def projection(i):
                    if mixed[i] and self.owned(module, index=i):
                        ys = self.shared(x, (layers[i],))
                        if ys is not None:
                            return ys[0]
                    return layers[i](x)
                y = F.silu(projection(0)).mul_(projection(1))
                if self.swiglu_quant:
                    self.record("swiglu_quant", False)
                return self.output(module, module.down, y, residual=_residual)
        use_output = self.swiglu_quant or self.tune or _residual is not None
        if eligible and use_output and pair is None:
            # Native SwiGLU computes SiLU before calling up. Hooks, adapters
            # and foreign projections can observe or mutate aliased storage.
            eligible = self.owned(module) and all(
                _plain(layer, torch.nn.Linear) or _linear_spec(layer, x.shape[-1]) is not None
                or (self.live_lora.get(module, self.lora) and _lora_plan(layer, x)[0] is not None)
                for layer in (module.gate, module.up))
        if eligible and use_output:
            gate, up = pair if pair is not None else (module.gate(x), module.up(x))
            return self.output(module, module.down, gate, up, _residual)
        if self.swiglu_quant:
            self.record("swiglu_quant", False)
        if _residual is not None:
            self.record("output_epilogue", False)
        if pair is not None:
            gate, up = pair
            return _add_residual(module.down(F.silu(gate).mul_(up)), _residual)
        return _add_residual(type(module).forward(module, x), _residual)


class Krea2FastPathApply:
    CATEGORY = "model/patch"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)

    @classmethod
    def INPUT_TYPES(cls):
        names = ("fused_pointwise", "fused_qk_rope", "native_gqa_sage", "shared_int8_quant", "debug_stats")
        required = {"model": ("MODEL",), **{name: ("BOOLEAN", {"default": name != "debug_stats"})
                                           for name in names}}
        # Comfy rejects missing required sockets even when they have defaults.
        # Existing saved v1 API prompts omit these three widgets.
        return {"required": required, "optional": {
            "fused_swiglu_quant": ("BOOLEAN", {"default": True}),
            "fused_output_epilogue": ("BOOLEAN", {"default": True}),
            "autotune_cutlass_tile": ("BOOLEAN", {"default": True}),
            "lora_fastpath": ("BOOLEAN", {"default": True}),
        }}

    def apply(self, model, fused_pointwise=True, fused_qk_rope=True, native_gqa_sage=True,
              shared_int8_quant=True, debug_stats=False, fused_swiglu_quant=True,
              fused_output_epilogue=True, autotune_cutlass_tile=True, lora_fastpath=True):
        from comfy.ldm.krea2 import model as krea
        from comfy.patcher_extension import CallbacksMP, WrappersMP
        dm = model.get_model_object("diffusion_model")
        if not isinstance(dm, krea.SingleStreamDiT):
            raise ValueError("Krea 2 FastPath requires a native SingleStreamDiT")
        clone = model.clone()
        # Reapplying the node replaces only this node's previous selection.
        clone.remove_injections(INJECTION_KEY)
        clone.remove_injections(krea_lora.PREPARE_KEY)
        clone.remove_callbacks_with_key(CallbacksMP.ON_EJECT_MODEL, INJECTION_KEY)
        clone.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, WRAPPER_KEY)
        run = FastPath(fused_pointwise, fused_qk_rope, native_gqa_sage, shared_int8_quant, debug_stats,
                       fused_swiglu_quant, fused_output_epilogue, autotune_cutlass_tile, lora_fastpath)
        if any((fused_pointwise, fused_qk_rope, native_gqa_sage, shared_int8_quant, fused_swiglu_quant,
                fused_output_epilogue, autotune_cutlass_tile)):
            krea_injection.manage(clone)
            if lora_fastpath:
                krea_lora.prepare_lora(clone)
            clone.set_injections(INJECTION_KEY, [krea_injection.ForwardInjection(run)])
        if debug_stats:
            clone.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, WRAPPER_KEY, run.sample)
        return (clone,)


FastPath.sample.preserves_krea_text = True
