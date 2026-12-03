"""Adapters for Comfy's v0.45 bypass and weight-space LoRA contracts."""
import math
from copy import copy
from types import FunctionType, MethodType
from weakref import WeakKeyDictionary, ref

import torch
import torch.nn.functional as F
from comfy.model_patcher import LowVramPatch
from comfy.patcher_extension import PatcherInjection
from . import krea_injection
from comfy.weight_adapter import BypassForwardHook, BypassInjectionManager, LoRAAdapter, adapters


_floats = (torch.float32, torch.bfloat16, torch.float16)


def _stock_method(cls, name):
    owner = next(base for base in cls.__mro__ if name in vars(base))
    fn = vars(owner)[name]
    if (isinstance(fn, FunctionType) and fn.__globals__.get("__name__") == owner.__module__
            and getattr(fn.__code__, "co_qualname", fn.__qualname__) == f"{owner.__qualname__}.{name}"):
        return fn
    return None


_adapter_methods = {name: _stock_method(LoRAAdapter, name)
                    for name in ("h", "g", "bypass_forward", "calculate_weight")}
_bypass = _stock_method(BypassForwardHook, "_bypass_forward")
_factory = _stock_method(BypassInjectionManager, "create_injections")
_lifecycle = {name: _stock_method(BypassForwardHook, name)
              for name in ("inject", "eject", "_move_adapter_weights_to_device")}
PREPARE_KEY = "krea2_fastpath.prepare_bypass"
_stock_methods = {cls: {name: _stock_method(cls, name) for name in ("h", "g", "bypass_forward")}
                  for cls in adapters}


class _WeakForward:
    def __init__(self, method):
        self.receiver = ref(method.__self__)
        self.function = method.__func__

    def __call__(self, *args, **kwargs):
        receiver = self.receiver()
        if receiver is None:
            raise ReferenceError("forward receiver was released")
        return self.function(receiver, *args, **kwargs)

    def method(self):
        receiver = self.receiver()
        return MethodType(self.function, receiver) if receiver is not None else None


class _LocalHook(BypassForwardHook):
    @property
    def module(self):
        return self.receiver()

    @module.setter
    def module(self, layer):
        self.receiver = ref(layer)

    def bind(self, patcher):
        layer = self.module
        dtype = layer.weight.dtype
        previous = layer.forward
        if isinstance(previous, MethodType) and previous.__self__ is layer:
            previous = _WeakForward(previous)
        self.had_forward = "forward" in vars(layer)
        self.had_force = "comfy_force_forward" in vars(layer)
        self.previous = previous
        self.previous_force = force = getattr(layer, "comfy_force_forward", False)
        self._move_adapter_weights_to_device(patcher.load_device, dtype if dtype in _floats else None)
        self.original_forward, self.original_force_forward = previous, force
        layer.comfy_force_forward = True
        layer.forward = self._bypass_forward


def factors(adapter, multiplier):
    if (type(adapter) is not LoRAAdapter or getattr(adapter, "is_conv", False)
            or any(name in vars(adapter) or getattr(type(adapter), name) is not native
                   for name, native in _adapter_methods.items())
            or type(adapter.weights) not in (list, tuple) or len(adapter.weights) != 6):
        return None
    up, down, alpha, mid, dora, reshape = adapter.weights
    if (mid is not None or dora is not None or reshape is not None
            or any(type(t) not in (torch.Tensor, torch.nn.Parameter) or t.layout != torch.strided
                   or t.ndim != 2 or t.dtype not in _floats or t.is_meta for t in (up, down))
            or down.shape[0] == 0 or up.shape[1] != down.shape[0]
            or type(multiplier) not in (int, float) or not math.isfinite(multiplier)
            or (alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha)))):
        return None
    scale = (1.0 if alpha is None else alpha / down.shape[0]) * multiplier
    return (down, up, scale) if math.isfinite(scale) else None


def standard_patches(patches):
    # The resident or VBAR cast weight already contains these deltas.
    return bool(patches) and all(
        isinstance(p, (list, tuple)) and len(p) == 5 and type(p[2]) in (int, float)
        and p[2] == 1 and p[3] is None and p[4] is None and factors(p[1], p[0]) is not None
        for p in patches)


def standard_lowvram(fn):
    return (type(fn) is LowVramPatch and fn.key in fn.patches
            and standard_patches(fn.patches[fn.key])
            and (fn.prepared_patches is None or standard_patches(fn.prepared_patches)))


def chain(layer, x, *, allow_unsupported=False):
    """Inspect the actual installed calls. Inner hooks add to the base first."""
    forward = layer.forward
    deltas = []
    seen = set()
    while isinstance(forward, MethodType) and forward.__func__ is _bypass:
        hook = forward.__self__
        if (type(hook) not in (BypassForwardHook, _LocalHook) or hook.module is not layer or id(hook) in seen
                or "_move_adapter_weights_to_device" in vars(hook)
                or type(hook)._move_adapter_weights_to_device is not _lifecycle["_move_adapter_weights_to_device"]):
            return None
        seen.add(id(hook))
        f = factors(hook.adapter, getattr(hook.adapter, "multiplier", 1.0))
        if f is None:
            methods = _stock_methods.get(type(hook.adapter))
            if (not allow_unsupported or not methods or any(
                    name in vars(hook.adapter) or getattr(type(hook.adapter), name) is not native
                    for name, native in methods.items())):
                return None
        else:
            down, up, scale = f
            if down.shape[1] != x.shape[-1] or up.shape[0] != layer.out_features:
                return None
            if scale or hook.adapter.multiplier != 0:
                deltas.append(f)
        forward = hook.original_forward
        if type(forward) is _WeakForward:
            forward = forward.method()
        if not isinstance(forward, MethodType):
            return None
        if forward.__func__ is not _bypass and hook.original_force_forward:
            return None
    if bool(seen) != bool(getattr(layer, "comfy_force_forward", False)):
        return None
    return forward, tuple(reversed(deltas))


def add_deltas(out, x, deltas, *, swiglu_up=None, record=None):
    """Only mutate the caller's fresh contiguous GEMM output."""
    from . import krea_swiglu_quant as producer
    flat = x.reshape(-1, x.shape[-1])
    activation = flat if swiglu_up is None else None
    dest = out.view(-1, out.shape[-1])
    for down, up, scale in deltas:
        down = down.to(device=x.device, dtype=x.dtype)
        up = up.to(device=x.device, dtype=x.dtype)
        low = None
        if swiglu_up is not None and activation is None:
            low = producer.swiglu_rank(x, swiglu_up, down)
            if record is not None:
                record("swiglu_rank", low is not None)
        if low is None:
            if activation is None:
                activation = F.silu(flat).mul_(swiglu_up.view_as(flat))
            low = F.linear(activation, down)
        if x.dtype == torch.float16 and abs(scale) < 1:
            # Preserve overflow before attenuation, including inf * 0 -> nan.
            dest.add_(F.linear(low, up).mul_(scale))
        else:
            dest.addmm_(low, up.T, beta=1.0, alpha=scale)


def _manager(injection):
    if type(injection) is not PatcherInjection:
        return None
    factory = BypassInjectionManager.create_injections
    if (factory is not _factory or _bypass is None or BypassForwardHook._bypass_forward is not _bypass
            or any(getattr(BypassForwardHook, name) is not fn for name, fn in _lifecycle.items())):
        return None
    managers = []
    for fn, name in ((injection.inject, "inject_all"), (injection.eject, "eject_all")):
        code = getattr(fn, "__code__", None)
        if (code not in factory.__code__.co_consts or code is None or code.co_name != name
                or fn.__globals__ is not factory.__globals__ or code.co_freevars != ("self",)):
            return None
        managers.append(fn.__closure__[0].cell_contents)
    m = managers[0]
    return m if type(m) is BypassInjectionManager and m is managers[1] else None


class LocalBypass:
    """Comfy shallow-copies injections to delegates. Resolve paths on each inject."""
    bindings = WeakKeyDictionary()

    def __init__(self, specs):
        self.specs = specs

    def inject(self, patcher):
        stacks = self.bindings.setdefault(patcher.model, WeakKeyDictionary())
        try:
            for path, template, strength in self.specs:
                try:
                    layer = patcher.model.get_submodule(path)
                except (AttributeError, IndexError, KeyError):
                    continue
                if not hasattr(layer, "weight"):
                    continue
                # inject() may replace weights, multiplier and conv metadata.
                # The tensor storage is read-only, only the adapter object is private.
                hook = _LocalHook(layer, copy(template), strength)
                hook.owner = ref(patcher)
                hook.bind(patcher)
                stacks.setdefault(layer, []).append(hook)
        except BaseException:
            self.restore(patcher)
            raise

    def eject(self, patcher):
        krea_injection.defer(patcher, self.restore)

    def restore(self, patcher):
        stacks = self.bindings.get(patcher.model)
        if stacks is None:
            return
        for layer, stack in list(stacks.items()):
            for i in reversed(range(len(stack))):
                hook = stack[i]
                if hook.owner() is not patcher:
                    continue
                if i + 1 < len(stack) and stack[i+1].previous == hook._bypass_forward:
                    successor = stack[i+1]
                    if successor.original_forward == hook._bypass_forward:
                        successor.original_forward = hook.original_forward
                        successor.original_force_forward = hook.original_force_forward
                    successor.previous, successor.previous_force = hook.previous, hook.previous_force
                    successor.had_forward, successor.had_force = hook.had_forward, hook.had_force
                elif layer.forward == hook._bypass_forward:
                    if hook.had_forward:
                        prev = hook.previous
                        layer.forward = prev.method() if type(prev) is _WeakForward else prev
                    else:
                        del layer.forward
                    if hook.had_force:
                        layer.comfy_force_forward = hook.previous_force
                    else:
                        del layer.comfy_force_forward
                else:
                    continue
                stack.pop(i)
            if not stack:
                del stacks[layer]
        if not stacks:
            self.bindings.pop(patcher.model, None)


def localize_managers(clone):
    # A downstream loader can add a manager after Apply, then Comfy can clone
    # it onto a new backing. Match hook identity on the backing that created it.
    for key, group in list(clone.injections.items()):
        replacements = []
        for injection in group:
            m = _manager(injection)
            if m is None:
                replacements.append(injection)
                continue
            # Match actual hooks, including managers that skipped missing keys.
            if any(type(h) is not BypassForwardHook or type(h.adapter) not in adapters
                   or vars(h).keys() & {*_lifecycle, "_bypass_forward"}
                   for h in m.hooks):
                replacements.append(injection)
                continue
            source = clone
            while source is not None:
                paths = {id(module): path for path, module in source.model.named_modules()}
                if all(id(h.module) in paths for h in m.hooks):
                    # Stock h() reads the adapter's current multiplier.
                    specs = tuple((paths[id(h.module)], h.adapter, h.adapter.multiplier) for h in m.hooks)
                    replacements.append(LocalBypass(specs))
                    break
                source = source.parent
            else:
                replacements.append(injection)
        if replacements != group:
            clone.set_injections(key, replacements)


def prepare_lora(clone):
    localize_managers(clone)
    # ModelPatcher iterates dictionary values in insertion order. The preparation
    # only replaces existing values, before any of their inject() calls.
    first = PatcherInjection(localize_managers, lambda patcher: None)
    clone.injections = {PREPARE_KEY: [first], **clone.injections}
