"""Sampling-scoped hidden-state forecasting for the native MOSS and Krea image models."""
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from time import perf_counter_ns
from weakref import WeakValueDictionary, ref

import numpy as np
import torch
from einops import rearrange
from comfy import model_management
from comfy.conds import CONDConstant

from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.krea2.model import SingleStreamDiT
from comfy.ldm.moss_image.model import MOSSImage, modulated_rms_norm
from comfy.patcher_extension import WrappersMP

KEY = "spectrum_moss_krea"
_capture = ContextVar("spectrum_head_capture", default=None)


@dataclass(frozen=True)
class Settings:
    degree: int
    warmup: int
    tail: int
    window: int
    history: int
    storage: str
    debug: bool
    tolerance: float = 0.0
    max_run: int = 2
    asymmetric: bool = False
    extra_skip: int = 1
    uncond_tolerance: float = 0.0
    device_fit: bool = False

    @property
    def adaptive(self):
        return self.tolerance > 0


class History:
    def __init__(self, signature, limit, slg=()):
        self.signature = signature
        self.slg = slg
        self.last_step = -1
        self.points = deque(maxlen=limit)
        self.anchors = 0
        self.remaining = 0
        self.on_host = False
        self.refs = ()

    def offload(self):
        self.on_host = True
        self.points = deque(((s, h.cpu()) for s, h in self.points), maxlen=self.points.maxlen)

    def record(self, sigma, hidden, storage):
        # The slice may share the whole packed sequence, including reference tokens.
        target = "cpu" if self.on_host or storage == "system_ram" else hidden.device
        self.points.append((sigma, hidden.detach().to(target, copy=True, memory_format=torch.contiguous_format)))
        self.anchors += 1

    def within_horizon(self, sigma, degree, max_ratio=16.0):
        """Guard against extreme finite extrapolation across any degree or clustered anchors."""
        if degree <= 0 or len(self.points) < 2:
            return True
        coords = [p[0] for p in self.points]
        lo, hi = min(coords), max(coords)
        span = hi - lo
        dist = abs(sigma - coords[-1])
        if span <= 0.0:
            return dist == 0.0
        if dist > max_ratio * span:
            return False
        # Check exact Lebesgue amplification (L1 norm of extrapolation weights) on CPU (<=8 floats, no GPU sync).
        times = torch.tensor((*coords, sigma), dtype=torch.float64)
        if degree == 1:
            offsets = times - times[0]
            center = offsets[:-1].mean()
            delta = offsets[:-1] - center
            variance = delta.square().sum()
            if variance.item() <= 0.0:
                return False
            weights = 1.0 / len(coords) + (offsets[-1] - center) * delta / variance
        else:
            t = (times - lo) * (2.0 / span) - 1.0
            basis = [torch.ones_like(t), t]
            for _ in range(2, degree + 1):
                basis.append(2.0 * t * basis[-1] - basis[-2])
            design = torch.stack(basis, dim=1)
            weights = design[-1] @ torch.linalg.pinv(design[:-1])
        return bool(torch.isfinite(weights).all() and weights.abs().sum().item() <= max_ratio)

    def predict(self, sigma, degree, device, *, on_device=False):
        coords, features = zip(*self.points)
        # Fit only the tiny time-domain matrix. Transfer a single predicted image
        # to the denoiser when retaining history in system RAM.
        fit_device = features[-1].device if on_device else "cpu"
        times = torch.tensor((*coords, sigma), device=fit_device,
                             dtype=torch.float32 if on_device else torch.float64)
        if on_device and degree == 0:
            weights = torch.full_like(times[:-1], 1 / len(coords))
        elif on_device and degree == 1:
            # The span of T0,T1 is the line. Centered regression gives exactly
            # its least-squares weights without a per-step CUDA SVD/synchronization.
            offsets = times - times[0]
            center = offsets[:-1].mean()
            delta = offsets[:-1] - center
            variance = delta.square().sum().clamp_min(torch.finfo(times.dtype).tiny)
            weights = 1 / len(coords) + (offsets[-1] - center) * delta / variance
        else:
            if on_device:
                lo, hi = torch.aminmax(times[:-1])
                t = (times - lo) * (2 / (hi - lo).clamp_min(torch.finfo(times.dtype).tiny)) - 1
            else:
                lo, hi = min(coords), max(coords)
                t = (times - lo) * (2 / (hi - lo)) - 1 if hi != lo else times * 0
            basis = [torch.ones_like(t)]
            if degree:
                basis.append(t)
            for _ in range(2, degree + 1):
                basis.append(2 * t * basis[-1] - basis[-2])
            design = torch.stack(basis, dim=1)
            weights = design[-1] @ torch.linalg.pinv(design[:-1])
        result = torch.zeros_like(features[-1], dtype=torch.float32)
        if on_device:
            for hidden, weight in zip(features, weights.unbind()):
                result.addcmul_(hidden, weight)
        else:
            for hidden, weight in zip(features, weights.tolist()):
                result.add_(hidden, alpha=weight)
        return result.to(device=device, dtype=features[-1].dtype)


class Moss:
    model_type = MOSSImage
    warmup = 4

    @staticmethod
    def call(executor, x, t, context, options, extra, save=None):
        if save is not None:
            # A replacement local to this call also leaves preprocess_refs alone.
            last = ("single_block", len(executor.class_obj.layers) - 1)

            def capture(args, tools):
                result = tools["original_block"](args)
                save(result["img"][:, :x.shape[-2] * x.shape[-1]])
                return result

            pr = dict(options.get("patches_replace") or {})
            dit = dict(pr.get("dit") or {})
            dit[last] = capture
            pr["dit"] = dit
            options = dict(options, patches_replace=pr)
        return executor(x, t, context, options, **extra)

    @staticmethod
    def head(dm, hidden, x, t):
        vec = dm.time_embedding(timestep_embedding(t, 256).to(x.dtype))
        shift, scale = dm.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)
        out = dm.final_linear_video(modulated_rms_norm(hidden, dm.final_norm_video, scale, shift))
        return out.transpose(1, 2).reshape(x.shape[0], dm.latent_channels, *x.shape[-2:])


class Krea:
    model_type = SingleStreamDiT
    warmup = 6

    @staticmethod
    def call(executor, x, t, context, options, extra, save=None):
        extra = extra.copy()
        def native():
            return executor(x, t, context, extra.pop("attention_mask", None),
                            extra.pop("ref_latents", None), options, **extra)

        if save is None:
            return native()
        dm = executor.class_obj
        length = ceil(x.shape[-2] / dm.patch) * ceil(x.shape[-1] / dm.patch)
        start = context.shape[1]

        def capture(module, args):
            if _capture.get() is save:
                slc = args[0][:, start:start + length]
                if len(module._forward_pre_hooks) > 1:
                    slc = slc.clone()
                save(slc)

        token = _capture.set(save)
        handle = dm.last.register_forward_pre_hook(capture, prepend=True)
        try:
            return native()
        finally:
            handle.remove()
            _capture.reset(token)

    @staticmethod
    def head(dm, hidden, x, t):
        vec = dm.tmlp(timestep_embedding(t, dm.tdim).unsqueeze(1).to(hidden.dtype))
        final = dm.last(hidden, vec)
        h, w = x.shape[-2:]
        out = rearrange(final, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                        h=ceil(h / dm.patch), w=ceil(w / dm.patch),
                        ph=dm.patch, pw=dm.patch, c=dm.channels)[..., :h, :w]
        if x.ndim == 5:
            out = out.reshape(x.shape[0], x.shape[2], dm.channels, h, w).movedim(1, 2)
        return out


def _option_signature(value, tensor_token=None, kv=False):
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: (type(kv[0]).__qualname__, repr(kv[0])))
        return frozenset((k, _option_signature(v, tensor_token, kv or k == "ref_kv")) for k, v in items)
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_option_signature(v, tensor_token, kv) for v in value))
    if isinstance(value, torch.Tensor):
        if tensor_token is not None:
            return tensor_token(value, kv)
        return (id(value), None if value.is_inference() else value._version)
    if value is None or isinstance(value, (str, int, float, bool)) or callable(value):
        return value
    return id(value)


def _row(value, rows, total):
    if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == total:
        return value[rows]
    return value


LARGE_BYTES = 4 * 1024**2
SAMPLE_INTERVALS = 512
_MISSING = object()
_UNCACHEABLE = object()


class _OpaqueCondition(Exception):
    """Stop traversing a conditioning tree as soon as an unsupported leaf is found."""


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _same_values(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if torch.equal(a, b):
        return True
    if a.is_complex():
        a = torch.view_as_real(a.resolve_conj())
        b = torch.view_as_real(b.resolve_conj())
    if a.is_floating_point():
        return bool(((a == b) | (a.isnan() & b.isnan())).all())
    return False


def _layout(v):
    return (v.untyped_storage().data_ptr(), v.storage_offset(), v.shape, v.stride(), v.dtype, v.device)


class _KVRevision:
    """The token owns its source while a branch uses it, preventing identity reuse."""
    def __init__(self, source):
        self.source = source
        self.snapshot = None
        self.revision = 0
        self.credited = False

    def token(self, run, batches=None):
        v = self.source
        if v.nbytes >= LARGE_BYTES:
            # Native MOSS ref_kv is immutable between steps. Inference tensors
            # have no version counter: writes outside the sampled points are
            # invisible. Ordinary tensors also track every versioned in-place
            # write via _version, even when the sampled bytes stay unchanged.
            self.snapshot = None
            stamp = run.fingerprint(v, batches)
            if not v.is_inference():
                stamp = (v._version, stamp)
        elif not v.is_inference():
            stamp = v._version
        else:
            if self.snapshot is None or not _same_values(self.snapshot, v):
                self.snapshot = v.detach().clone()
                self.revision += 1
            stamp = self.revision
        return self, _layout(v), stamp


class _LayerSamples:
    """Reuse strided sample views for homogeneous contiguous, unversioned layer caches."""
    def __init__(self, root, tree, layout, revisions):
        self.root = root
        self.tree = tree
        self.layout = layout
        self.revisions = revisions  # own the source tensors and their accounting across branch changes
        self.links = []
        stack = [root]
        while stack:
            container = stack.pop()
            if isinstance(container, (dict, tuple, list)):
                children = tuple(container.items() if isinstance(container, dict) else enumerate(container))
                self.links.append((container, children))
                stack.extend(child for _, child in children)
        self.cpu = revisions[0].source.device.type == "cpu"
        self.parts = []
        # Short, evenly spaced contiguous windows reduce cache-line/TLB traffic
        # and allow one strided descriptor per leaf. Include both ends and the midpoint.
        budget = max(6, min(SAMPLE_INTERVALS + 1, 4096 // len(revisions)))
        intervals = 2
        while 2 * intervals * (2 * intervals + 1) <= budget:
            intervals *= 2
        n = revisions[0].source.numel()
        width_limit = budget // (intervals + 1)
        window = width_limit - (width_limit - n) % intervals
        step = (n - window) // intervals
        for revision in revisions:
            v = revision.source
            width = v.element_size()
            raw = v.detach().view(-1).view(torch.uint8).view(n, width)
            sample = raw.as_strided((intervals+1, window, width), (step*width, width, 1))
            if self.cpu:
                # DLPack borrows storage without changing its resizability.
                dtype = f"u{width}" if width <= 8 else f"V{width}"
                self.parts.append(np.from_dlpack(sample).view(dtype)[..., 0])
            else:
                self.parts.append(sample)

    def stamp(self):
        if self.cpu:
            return np.concatenate(self.parts).tobytes()
        return torch.cat(self.parts).cpu().numpy().tobytes()

    def unchanged_layout(self):
        # Never compare containers by value: a Python equality comparison could
        # dispatch a full torch.eq. Check the saved edges, then each live view.
        for container, children in self.links:
            if len(container) != len(children):
                return False
            if isinstance(container, dict):
                if any(container.get(k, _MISSING) is not child for k, child in children):
                    return False
            elif any(container[k] is not child for k, child in children):
                return False
        return all(_layout(r.source) == meta for r, (_, meta) in zip(self.revisions, self.layout))


class _PackedRow:
    """CONDList and CFG batching may produce fresh tensors with equal row values."""
    def __init__(self, run, owner, row):
        if getattr(row, "is_quantized", False):
            self.dtype_device = None
            return
        self.large = owner.nbytes >= LARGE_BYTES
        self.dtype_device = (row.dtype, row.device)
        self.version = None if owner.is_inference() else owner._version
        if self.large:
            self.sample = run.fingerprint(row)
            self.owner = owner
            self.layout = _layout(row)
        else:
            self.version_owner = None if self.version is None else ref(owner)
            self.value = row.detach().clone()

    def matches(self, run, owner, row):
        if (getattr(row, "is_quantized", False) or self.dtype_device != (row.dtype, row.device)
                or self.large != (owner.nbytes >= LARGE_BYTES)):
            return False
        if not self.large:
            if self.version_owner is not None and self.version_owner() is owner and self.version != owner._version:
                return False
            if not _same_values(self.value, row):
                return False
            self.version = None if owner.is_inference() else owner._version
            self.version_owner = None if self.version is None else ref(owner)
            return True
        return (self.owner is owner and self.layout == _layout(row)
                and (self.version is None or self.version == owner._version)
                and self.sample == run.fingerprint(row))


def _branch_inputs(i, n, x, t, context, options, extra):
    width = x.shape[0] // n
    rows = slice(i * width, (i + 1) * width)
    local = dict(options, cond_or_uncond=options["cond_or_uncond"][i:i+1],
                 uuids=options["uuids"][i:i+1], sigmas=_row(options["sigmas"], rows, len(x)))
    kwargs = {k: _row(v, rows, len(x)) for k, v in extra.items()}
    if extra.get("ref_latents") is not None:
        kwargs["ref_latents"] = [_row(v, rows, len(x)) for v in extra["ref_latents"]]
    if extra.get("krea_text_slots") is not None:
        kwargs["krea_text_slots"] = extra["krea_text_slots"][i:i+1]
    return x[rows], _row(t, rows, len(x)), _row(context, rows, len(x)), local, kwargs


class Run:
    def __init__(self, settings, sigmas, patcher):
        self.cfg = settings
        self.patcher = patcher
        schedule = () if _capturing() else sigmas.detach().cpu().tolist()
        self.steps = sigmas.numel() - 1
        self.indices = {}
        for i, sigma in enumerate(schedule[:-1]):
            self.indices[sigma] = i if sigma not in self.indices else None
        self.branches = {}
        self.kv_revisions = WeakValueDictionary()
        self.layer_plans = WeakValueDictionary()
        self.sample_indices = {}
        self.kv_clone_bytes_avoided = 0
        self.large_tensor_fingerprints = 0
        self.kv_refreshes = self.kv_refresh_ns = 0
        self.edit_snapshots_fit = True
        self.actual = self.forecast = 0
        self.counts = [[0, 0], [0, 0]]
        self.errors = [[], []]
        self.slg_resets = 0
        self.host_only = False
        self.history_devices = set()

    def count(self, labels, forecast=False):
        if forecast:
            self.forecast += 1
        else:
            self.actual += 1
        for label in labels:
            if label in (0, 1):
                self.counts[label][int(forecast)] += 1

    def invalidate(self, ids):
        if ids and (self.cfg.adaptive or self.cfg.asymmetric):
            for branch in ids:
                self.branches.pop(branch, None)
        else:
            self.branches.clear()

    def summary(self):
        fields = [f"actual={self.actual}", f"forecast={self.forecast}"]
        for label, name in enumerate(("cond", "uncond")):
            actual, forecast = self.counts[label]
            errors = self.errors[label]
            mean = f"{sum(errors)/len(errors):.6g}" if errors else "n/a"
            fields.extend((f"{name}_actual={actual}", f"{name}_forecast={forecast}",
                           f"mean_rel_err_{name}={mean}"))
        devices = ",".join(sorted(self.history_devices)) or "none"
        return " ".join(fields + [f"slg_resets={self.slg_resets}", f"history_devices={devices}",
                                  f"kv_clone_bytes_avoided={self.kv_clone_bytes_avoided}",
                                  f"large_tensor_fingerprints={self.large_tensor_fingerprints}",
                                  f"kv_refreshes={self.kv_refreshes}", f"kv_refresh_ns={self.kv_refresh_ns}"])

    def offload(self):
        self.host_only = True
        for history in self.branches.values():
            history.offload()

    def archive(self, history, sigma, hidden):
        storage = self.cfg.storage
        if storage == "auto" and not self.host_only and hidden.device.type == "cuda":
            # Budget for both CFG histories, FP32 accumulation, and the head replay.
            # Driver-free bytes exclude allocations cached for the active model.
            size = hidden.numel() * hidden.element_size()
            branches = max(2, len(self.branches))
            reserved = sum(len(h.points) * h.points[-1][1].nbytes for h in self.branches.values()
                           if h.points and h.points[-1][1].is_cuda)
            need = max(0, branches * self.cfg.history * size - reserved)
            need += hidden.numel() * 4 + branches * size + model_management.minimum_inference_memory()
            free, _ = torch.cuda.mem_get_info(hidden.device)
            if free < need:
                self.offload()
        target = "system_ram" if self.host_only else storage
        history.record(sigma, hidden, target)
        if self.cfg.debug:
            self.history_devices.add("cpu" if target == "system_ram" else str(hidden.device))

    def auto_retry(self, fn):
        try:
            return fn()
        except torch.OutOfMemoryError:
            if self.cfg.storage != "auto" or self.host_only:
                raise
        # Leave the exception scope before retrying to release temporary tensors.
        self.offload()
        return fn()

    def budget(self, error, label):
        cfg = self.cfg
        asymmetric = cfg.asymmetric and label == 1
        tolerance = (cfg.uncond_tolerance or cfg.tolerance) if asymmetric else cfg.tolerance
        limit = cfg.max_run + (cfg.extra_skip if asymmetric else 0)
        if not isfinite(error) or error > tolerance:
            return 0
        if error == 0 or limit == 0:
            return limit
        # Allow a longer horizon only with error headroom (quadratic growth).
        return int(min(limit, sqrt(tolerance / error)))

    def fingerprint(self, v, batches=None):
        # Packed native K/V uses one small gather and host transfer. For strided
        # views index the original dimensions: flatten/reshape could copy gigabytes.
        if getattr(v, "is_quantized", False):
            return _UNCACHEABLE
        contiguous = v.is_contiguous()
        key = (v.shape, contiguous, v.device)
        indices = self.sample_indices.get(key)
        if indices is None:
            n = v.numel()
            i = torch.arange(SAMPLE_INTERVALS + 1, device="cpu", dtype=torch.int64)
            linear = i * (n - 1) // SAMPLE_INTERVALS
            # Stagger alternate bins to avoid sampling a single channel in aligned K/V.
            linear[1::2] += n // (3 * SAMPLE_INTERVALS)
            linear[SAMPLE_INTERVALS // 2] = n // 2
            coords = (linear,) if contiguous else torch.unravel_index(linear, v.shape)
            indices = self.sample_indices[key] = tuple(c.to(v.device) for c in coords)
        with torch.no_grad():
            samples = v.view(-1).index_select(0, indices[0]) if contiguous else v[indices]
            raw = samples.resolve_conj().resolve_neg().contiguous().view(torch.uint8)
        if self.cfg.debug:
            self.large_tensor_fingerprints += 1
        if batches is not None and raw.is_cuda:
            group = batches.setdefault(raw.device, [])
            group.append(raw)
            return len(group) - 1
        return raw.cpu().numpy().tobytes()

    def revision(self, value, kv):
        revision = self.kv_revisions.get(id(value))
        if revision is None:
            revision = self.kv_revisions[id(value)] = _KVRevision(value)
        if self.cfg.debug and kv and not revision.credited and value.is_inference() and value.nbytes >= LARGE_BYTES:
            self.kv_clone_bytes_avoided += value.nbytes
            revision.credited = True
        return revision

    def tensor_token(self, value, *, kv=False, batches=None):
        if getattr(value, "is_quantized", False):
            return _UNCACHEABLE
        return self.revision(value, kv).token(self, batches)

    def layered_token(self, value):
        plan = self.layer_plans.get(id(value))
        if plan is not None and plan.root is value and plan.unchanged_layout():
            if self.cfg.debug:
                self.large_tensor_fingerprints += len(plan.revisions)
            return plan.tree, plan, plan.stamp()
        leaves = []
        def collect(v, _kv):
            leaves.append(v)
            return len(leaves) - 1
        tree = _option_signature(value, collect)
        if not leaves:
            return tree
        if any(getattr(v, "is_quantized", False) for v in leaves):
            return _UNCACHEABLE
        key = id(leaves[0])
        plan = self.layer_plans.get(key)
        layout = tuple((id(v), _layout(v)) for v in leaves)
        if plan is None or layout != plan.layout or tree != plan.tree:
            device = leaves[0].device
            width = leaves[0].element_size()
            length = leaves[0].numel()
            if not all(v.device == device and v.element_size() == width and v.numel() == length
                       and v.is_inference() and v.is_contiguous() and not (v.is_conj() or v.is_neg())
                       and v.nbytes >= LARGE_BYTES for v in leaves):
                return self.condition_signature(value, kv=True)
            revisions = tuple(self.revision(v, True) for v in leaves)
            plan = _LayerSamples(value, tree, layout, revisions)
            self.layer_plans[key] = self.layer_plans[id(value)] = plan
        if self.cfg.debug:
            self.large_tensor_fingerprints += len(leaves)
        return tree, plan, plan.stamp()

    def condition_signature(self, value, *, kv=False):
        if isinstance(value, torch.Tensor):
            return self.tensor_token(value, kv=kv)
        # Layered caches need only one device-to-host synchronization per device.
        # Remember the leaf position in the signature as dictionary order may vary.
        batches = {}
        def leaf(v, is_kv):
            token = self.tensor_token(v, kv=is_kv, batches=batches)
            if token is _UNCACHEABLE:
                raise _OpaqueCondition
            return token
        try:
            signature = _option_signature(value, leaf, kv)
        except _OpaqueCondition:
            return _UNCACHEABLE
        if batches:
            stamps = frozenset((dev, torch.cat(parts).cpu().numpy().tobytes()) for dev, parts in batches.items())
            return signature, stamps
        return signature

    def edit_states(self, ids, batch, kv, refs):
        if isinstance(kv, torch.Tensor) and (not kv.ndim or not kv.shape[0]):
            return _UNCACHEABLE
        if any(getattr(v, "is_quantized", False) for v in refs):
            return _UNCACHEABLE
        timed = self.cfg.debug and kv is not None
        if timed:
            before = self.kv_clone_bytes_avoided
            start_ns = perf_counter_ns()
        if isinstance(kv, (list, tuple, dict)):
            kv_token = self.layered_token(kv)
        else:
            kv_token = self.condition_signature(kv, kv=True)
        if kv_token is _UNCACHEABLE:
            return _UNCACHEABLE
        if timed and before == self.kv_clone_bytes_avoided:
            self.kv_refresh_ns += perf_counter_ns() - start_ns
            self.kv_refreshes += 1

        states = []
        width = batch // len(ids)
        for i, branch in enumerate(ids):
            start = i * width
            # Comfy repeats shared references across the original packed batch.
            # A change of CFG order can change the starting row of that repeat.
            kv_phase = start % len(kv) if isinstance(kv, torch.Tensor) else 0
            rows = [_row(v, slice(start, start + width), batch) for v in refs]
            layout = tuple((start % v.shape[0] if v.ndim and v.shape[0] and v.shape[0] != batch else 0,
                            row.shape, row.dtype, row.device)
                           for v, row in zip(refs, rows))
            history = self.branches.get(branch)
            saved = history.refs if history is not None else ()
            snapshots = []
            for j, (v, row) in enumerate(zip(refs, rows)):
                old = saved[j] if j < len(saved) else None
                snapshots.append(old if old is not None and old.matches(self, v, row)
                                 else _PackedRow(self, v, row))
            if tuple(snapshots) != saved:
                saved = tuple(snapshots)
            states.append(((kv_token, kv_phase, layout), saved))
        return states

    def evaluate(self, adapter, executor, x, t, context, options, extra):
        cfg = self.cfg
        dm = executor.class_obj
        labels = tuple(options.get("cond_or_uncond", ()))
        uuids = tuple(options.get("uuids", ()))
        ids = tuple(zip(labels, uuids))
        sigmas = options.get("sigmas")
        v2 = cfg.adaptive or cfg.asymmetric
        def bypass():
            self.count(labels)
            return adapter.call(executor, x, t, context, options, extra)

        pr = options.get("patches_replace") or {}
        pr_dit = pr.get("dit") or {}
        pr_other = any(k != "dit" and v for k, v in pr.items())
        last_key = ("single_block", len(dm.layers) - 1) if adapter is Moss and hasattr(dm, "layers") else None
        pr_collision = last_key is not None and last_key in pr_dit
        warmup = max(cfg.warmup, cfg.degree + 2) if cfg.adaptive else cfg.warmup
        if (_capturing() or not ids or len(labels) != len(uuids) or len(set(ids)) != len(ids)
                or not x.shape[0] or x.shape[0] % len(ids) or sigmas is None
                or any(options.get(k) for k in ("patches", "multigpu_thread_device"))
                or pr_other or pr_collision
                or extra.get("control") is not None or self.patcher.current_hooks is not None
                or (not v2 and cfg.window == 1) or cfg.history <= cfg.degree
                or warmup + cfg.tail >= self.steps):
            self.invalidate(ids if len(labels) == len(uuids) else ())
            return bypass()
        clocks = sigmas.detach().reshape(-1).tolist()
        sigma = clocks[0] if clocks and all(v == clocks[0] for v in clocks) else None
        index = self.indices.get(sigma)
        if index is None:  # An internal solver evaluation cannot consume a scheduled anchor.
            return bypass()

        if index >= self.steps - cfg.tail:
            self.invalidate(ids)
            return bypass()

        refs = extra.get("ref_latents") or ()
        kv = extra.get("ref_kv")
        volatile = {KEY, "sigmas", "sample_sigmas", "uuids", "cond_or_uncond", "patches_replace"}
        if self.edit_snapshots_fit:
            try:
                packed = list(refs)
                if adapter in (Moss, Krea):
                    packed.append(context)  # c_crossattn after BaseModel._apply_model
                packed.extend(extra[k] for k in ("context_attention_bias", "attention_mask", "mask")
                              if isinstance(extra.get(k), torch.Tensor))
                edits = self.edit_states(ids, len(x), kv, packed)
                # Krea's text slots are internal caches of the context tracked above.
                observed = {"ref_kv", "ref_latents", "context_attention_bias", "attention_mask", "mask",
                            "krea_text_slots", "ref_latents_method", "control"}
                other_opts = self.condition_signature((
                    {k: v for k, v in options.items() if k not in volatile},
                    {k: v for k, v in extra.items() if k not in observed}))
            except torch.OutOfMemoryError:
                self.edit_snapshots_fit = False
        if not self.edit_snapshots_fit or edits is _UNCACHEABLE or other_opts is _UNCACHEABLE:
            self.invalidate(ids)
            return bypass()

        def shape(name):
            tensor = extra.get(name)
            return tuple(tensor.shape[1:]) if tensor is not None else None

        dit_sig = _option_signature(pr_dit)
        slg = ()
        if adapter is Moss and pr_dit:
            from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
            codes = SkipLayerGuidanceDiTSimple.execute.__code__.co_consts
            slg = tuple(sorted(key for key, fn in pr_dit.items()
                               if getattr(fn, "__name__", None) == "skip" and getattr(fn, "__code__", None) in codes))
        width = x.shape[0] // len(ids)
        common = (dm, self.patcher.patches_uuid, x.device, x.dtype, width,
                  tuple(x.shape[1:]), tuple(context.shape[1:]), extra.get("ref_latents_method"),
                  shape("attention_mask"), shape("context_attention_bias"), dit_sig, other_opts)
        histories = []
        decisions = []
        for branch, (edit_signature, saved) in zip(ids, edits):
            signature = (common, edit_signature)
            h = self.branches.get(branch)
            if h is not None and h.slg != slg:
                self.slg_resets += 1
            if (h is None or h.signature != signature or index <= h.last_step
                    or (v2 and h.last_step != index - 1)
                    or h.refs is not saved):
                h = self.branches[branch] = History(signature, cfg.history, slg)
                h.refs = saved
            ready = h.last_step == index - 1 and len(h.points) > cfg.degree
            if v2:
                forecast = ready and h.anchors >= cfg.warmup and h.remaining > 0
            else:
                forecast = ready and index >= cfg.warmup and (index - cfg.warmup) % cfg.window != 0
            decisions.append(forecast and h.within_horizon(sigma, cfg.degree))
            histories.append(h)
        for h in histories:
            h.last_step = index

        args = (x, t, context, options, extra)
        # Preserve the original native batch when all decisions agree. For opaque
        # auxiliary conditioning a mixed batch can safely take a fresh anchor.
        known = {"control", "ref_kv", "ref_latents", "ref_latents_method", "attention_mask",
                 "context_attention_bias", "krea_text_slots"}
        batch_options = volatile | {"wrappers", "callbacks", "patches", "rope_options",
                                    "prefetch_dynamic_vbars", "optimized_attention_override"}
        split_safe = (not extra.keys() - known and not options.keys() - batch_options
                      and not pr_dit and not options.get("callbacks")
                      and (kv is None or (isinstance(kv, torch.Tensor) and len(kv) in (1, len(x))))
                      and all(len(v) in (1, len(x)) for v in refs))
        if v2 and any(decisions) and not all(decisions) and split_safe:
            rows = []
            for i, (h, forecast) in enumerate(zip(histories, decisions)):
                sliced = _branch_inputs(i, len(ids), *args)
                rows.append(self.group(adapter, executor, sliced, [h], index, sigma, forecast))
            return torch.cat(rows)
        return self.group(adapter, executor, args, histories, index, sigma, all(decisions), split_safe)

    def group(self, adapter, executor, args, histories, index, sigma, forecast, split_safe=False):
        x, t, context, options, extra = args
        cfg = self.cfg
        labels = options["cond_or_uncond"]
        modern_fit = cfg.adaptive or cfg.asymmetric or cfg.device_fit or cfg.storage == "auto"

        def predict(h):
            return h.predict(sigma, cfg.degree, x.device, on_device=modern_fit)

        def forecast_output():
            chunks = [predict(h) for h in histories]
            hidden = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
            n = len(histories)
            valid_hidden = torch.isfinite(hidden).reshape(n, -1).all(1)
            output = adapter.head(executor.class_obj, hidden, x, t)
            valid = valid_hidden & torch.isfinite(output).reshape(n, -1).all(1)
            return output, valid.tolist()

        if forecast:
            output, valid = self.auto_retry(forecast_output)
            for h, ok in zip(histories, valid):
                if not ok:
                    h.remaining = h.anchors = 0
                    h.points.clear()
            if all(valid) or (any(valid) and split_safe):
                accepted = [label for label, ok in zip(labels, valid) if ok]
                self.count(accepted, True)
                if cfg.debug and (cfg.adaptive or cfg.asymmetric):
                    print(f"[Spectrum step={index}] labels={accepted} forecast", flush=True)
                for h, ok in zip(histories, valid):
                    if ok:
                        h.remaining -= 1
                if all(valid):
                    return output
                rows = list(output.chunk(len(histories)))
                for i, ok in enumerate(valid):
                    if not ok:
                        sliced = _branch_inputs(i, len(histories), *args)
                        rows[i] = self.group(adapter, executor, sliced, [histories[i]], index, sigma, False)
                        histories[i].remaining = 0
                return torch.cat(rows)

        # Archive after returning from the native forward and its allocation
        # recording scope. The callback only borrows the image-token view.
        self.count(labels)
        if (cfg.adaptive or cfg.asymmetric) and index + 1 >= self.steps - cfg.tail:
            return adapter.call(executor, *args)
        captured = []
        output = adapter.call(executor, *args, captured.append)
        if len(captured) != 1:
            self.invalidate(zip(labels, options["uuids"]))
            return output
        for i, (label, h, chunk, actual) in enumerate(zip(
                labels, histories, captured[0].chunk(len(histories)), output.chunk(len(histories)))):
            error = None
            if (cfg.adaptive or (cfg.asymmetric and cfg.debug)) and len(h.points) > cfg.degree:
                rows = slice(i * len(actual), (i + 1) * len(actual))
                def residual():
                    estimated = adapter.head(executor.class_obj, predict(h), x[rows], _row(t, rows, len(x)))
                    reference = actual.float()
                    return (torch.linalg.vector_norm(estimated.float() - reference) /
                            (torch.linalg.vector_norm(reference) + 1e-8)).item()
                error = self.auto_retry(residual)
                if cfg.adaptive:
                    h.remaining = min(self.budget(error, label), max(0, self.steps - cfg.tail - index - 1))
                if cfg.debug and label in (0, 1):
                    self.errors[label].append(error)
            if cfg.asymmetric and not cfg.adaptive and (not forecast or valid[i]):
                h.remaining = cfg.window - 1 + (cfg.extra_skip if label == 1 else 0)
            self.auto_retry(lambda: self.archive(h, sigma, chunk))
            if cfg.debug and (cfg.adaptive or cfg.asymmetric):
                print(f"[Spectrum step={index}] label={label} actual rel_err={error} budget={h.remaining}", flush=True)
        return output


def _is_simple_slg(callback):
    # Simple SLG delegates to native batching; evaluate() sees the real branch
    # labels and the skip patch in its signature. Comfy can load nodes_slg.py
    # under a path-based module name, so compare the actual callback code.
    code = getattr(callback, "__code__", None)
    if code is None or code.co_name != "calc_cond_batch_function":
        return False
    from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
    return code in SkipLayerGuidanceDiTSimple.execute.__code__.co_consts


class _PackedKVCondition(CONDConstant):
    def can_concat(self, other):
        # Comfy compares constants before diffusion dispatch. A sampled match
        # cannot authorize substituting one producer's cache for another's.
        if self.cond is other.cond:
            return True
        if (self.cond.is_quantized or getattr(other.cond, "is_quantized", False)
                or self.cond.nbytes >= LARGE_BYTES or getattr(other.cond, "nbytes", 0) >= LARGE_BYTES):
            return False
        return super().can_concat(other)


def _moss_cfg(executor, model, conds, x, timestep, model_options):
    def prepared(entry):
        fields = entry.get("model_conds", {})
        kv = fields.get("ref_kv")
        if type(kv) is CONDConstant and isinstance(kv.cond, torch.Tensor):
            return dict(entry, model_conds=dict(fields, ref_kv=_PackedKVCondition(kv.cond)))
        return entry

    local = [[prepared(entry) for entry in group] if group is not None else None for group in conds]
    return executor(model, local, x, timestep, model_options)


class Apply:
    CATEGORY = "model/patch"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "enabled": ("BOOLEAN", {"default": True}),
            "degree": ("INT", {"default": 1, "min": 0}),
            "warmup_steps": ("INT", {"default": cls.adapter.warmup, "min": 0}),
            "tail_actual_steps": ("INT", {"default": 2, "min": 0}),
            "window": ("INT", {"default": 2, "min": 1}),
            "max_history": ("INT", {"default": 8, "min": 1}),
            "history_storage": (["system_ram", "gpu"],), "debug_stats": ("BOOLEAN", {"default": False})},
            "optional": {
                "adaptive_error_tol": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 0.001,
                    "tooltip": "Relative velocity error. Zero selects the fixed schedule."}),
                "max_consecutive_forecasts": ("INT", {"default": 2, "min": 0}),
                "asymmetric_cfg": ("BOOLEAN", {"default": False}),
                "uncond_extra_skip": ("INT", {"default": 1, "min": 0}),
                "uncond_error_tol": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 0.001,
                    "tooltip": "Optional tolerance for asymmetric unconditional CFG. Zero inherits the main tolerance."}),
                "history_device": (["default", "auto", "system_ram", "gpu"], {
                    "tooltip": "Default uses history_storage for fixed Wave 3D and auto for v2."})}}

    def apply(self, model, enabled, degree, warmup_steps, tail_actual_steps, window, max_history,
              history_storage, debug_stats, adaptive_error_tol=0.0, max_consecutive_forecasts=2,
              asymmetric_cfg=False, uncond_extra_skip=1, uncond_error_tol=0.0, history_device="default", prefer_sage=False):
        if not enabled:
            return (model,)
        adapter = self.adapter
        if not isinstance(model.get_model_object("diffusion_model"), adapter.model_type):
            raise ValueError(f"Expected a native {adapter.model_type.__name__} diffusion model")
        if min(degree, warmup_steps, tail_actual_steps) < 0 or min(window, max_history) < 1:
            raise ValueError("Invalid Spectrum schedule or history length")
        if (not all(isfinite(v) and v >= 0 for v in (adaptive_error_tol, uncond_error_tol))
                or min(max_consecutive_forecasts, uncond_extra_skip) < 0):
            raise ValueError("Invalid Spectrum error tolerance or forecast length")
        storage = history_device
        if storage == "default":
            storage = "auto" if adaptive_error_tol or asymmetric_cfg else history_storage
        if storage not in ("auto", "gpu", "system_ram"):
            raise ValueError(f"Unknown Spectrum history device {storage!r}")
        settings = Settings(degree, warmup_steps, tail_actual_steps, window, max_history, storage, debug_stats,
                            adaptive_error_tol, max_consecutive_forecasts, asymmetric_cfg,
                            uncond_extra_skip, uncond_error_tol, history_device != "default")

        def sample(executor, guider, sigmas, extra_args, *args, **kwargs):
            if _capturing():
                return executor(guider, sigmas, extra_args, *args, **kwargs)
            run = Run(settings, sigmas, guider.model_patcher)
            opts = extra_args["model_options"]
            tx = dict(opts.get("transformer_options", {}), **{KEY: run})
            local = dict(extra_args, model_options=dict(opts, transformer_options=tx))
            try:
                return executor(guider, sigmas, local, *args, **kwargs)
            finally:
                if settings.debug:
                    print(f"[Spectrum {adapter.__name__}] {run.summary()}", flush=True)
                run.branches.clear()
                run.sample_indices.clear()

        def dispatch(executor, x, t, context, opts, extra):
            run = opts.get(KEY)
            wrappers = opts.get("wrappers", {})
            others = any(key != KEY and entries for kind in (WrappersMP.APPLY_MODEL, WrappersMP.DIFFUSION_MODEL)
                         for key, entries in wrappers.get(kind, {}).items())
            model_options = run.patcher.model_options if run is not None else {}
            batch_fn = model_options.get("sampler_calc_cond_batch_function")
            if (run is None or others or model_options.get("model_function_wrapper")
                    or (batch_fn is not None and not (adapter is Moss and _is_simple_slg(batch_fn)))):
                if run is not None:
                    labels = opts.get("cond_or_uncond", ())
                    run.count(labels)
                    ids = opts.get("uuids", ())
                    run.invalidate(tuple(zip(labels, ids)) if len(labels) == len(ids) else ())
                return adapter.call(executor, x, t, context, opts, extra)
            return run.evaluate(adapter, executor, x, t, context, opts, extra)

        if adapter is Moss:
            def diffusion(executor, x, timestep, context, transformer_options, **extra):
                return dispatch(executor, x, timestep, context, transformer_options, extra)
        else:
            def diffusion(executor, x, timesteps, context, attention_mask, ref_latents, transformer_options, **extra):
                return dispatch(executor, x, timesteps, context, transformer_options,
                                dict(extra, attention_mask=attention_mask, ref_latents=ref_latents))

        clone = model.clone()
        if adapter is Moss and prefer_sage:
            # Use the registry directly so machines without Sage can still load
            # the workflow and pass ComfyUI's widget validation.
            from comfy.ldm.modules import attention
            lookup = getattr(attention, "get_attention_function", None)
            sage = lookup("sage", None) if lookup else None
            if sage is not None and hasattr(clone, "set_model_optimized_attention"):
                clone.set_model_optimized_attention(sage)
        wrappers = [(WrappersMP.SAMPLER_SAMPLE, sample), (WrappersMP.DIFFUSION_MODEL, diffusion)]
        if adapter is Moss:
            wrappers.append((WrappersMP.CALC_COND_BATCH, _moss_cfg))
        for kind, wrapper in wrappers:
            wrapper.preserves_krea_text = True
            clone.remove_wrappers_with_key(kind, KEY)
            clone.add_wrapper_with_key(kind, KEY, wrapper)
        return (clone,)


class ApplyMoss(Apply):
    adapter = Moss

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["optional"]["prefer_sage"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "When Spectrum is enabled, prefer registered SageAttention. Otherwise keep the current backend."
        })
        return inputs


class ApplyKrea(Apply):
    adapter = Krea
