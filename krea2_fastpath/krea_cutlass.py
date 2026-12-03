"""Optional Kitchen 0.2.41 CUTLASS entry points on already quantized activations."""
from collections import OrderedDict
from contextlib import nullcontext
import threading
import time

import torch


_tiles = OrderedDict()
_lock = threading.Lock()


def device_scope(tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


def aligned(tensor):
    tensor = tensor.contiguous()
    if tensor.data_ptr() % 16:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
        if tensor.data_ptr() % 16:
            raise NotImplementedError("Unsupported CUTLASS pointer alignment")
    return tensor


def gemm_operands(q, w, rows, scale):
    return (aligned(q), aligned(w), aligned(rows.to(q.device, torch.float32)),
            aligned(scale.to(q.device, torch.float32)))


def _binding(backend, name, q, weight):
    fn = getattr(getattr(backend, "_C", None), name, None)
    supports = getattr(backend, "_cuda_device_supports_cutlass_int8_dequant", None)
    prefer_cublas = getattr(backend, "_prefer_cublas_int8_fallback", None)
    if (not callable(fn) or getattr(backend, "_DISABLE_CUTLASS_INT8", True)
            or not callable(supports) or not callable(prefer_cublas) or not supports(q)
            or not callable(getattr(backend, "_wrap_for_dlpack", None))
            or not hasattr(backend, "DTYPE_TO_CODE")):
        return None
    m, k = q.shape
    if prefer_cublas(m, weight.shape[0], k, q.get_device()):
        return None
    return fn


def _choose_tile(configs, launch, stream):
    # Compare distinct candidates against identical call-local operands/output.
    # Reverse the order for a second pass when the first fits the timing budget.
    times = {}
    started = time.perf_counter()
    # Prime library loading, clocks, and operand cache state before recording
    # the first candidate. Queue this on the same stream as all timing events.
    launch(configs[0])
    for order in (configs, tuple(reversed(configs))):
        trials = []
        for config in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(stream)
            if not launch(config):
                times.pop(config, None)
                continue
            end.record(stream)
            trials.append((config, start, end))
        if not trials:
            return None
        trials[-1][2].synchronize()
        for config, start, end in trials:
            elapsed = start.elapsed_time(end)
            times[config] = min(times.get(config, elapsed), elapsed)
        if 2 * (time.perf_counter() - started) + min(times.values()) / 1000 >= .015:
            break
    return min(times, key=times.get) if times else None


def tuned_gemm(backend, q, w, rows, scale, dtype):
    if dtype != torch.bfloat16:
        return None
    binding = _binding(backend, "cutlass_int8_dequant_config", q, w)
    select = getattr(getattr(backend, "_C", None), "cutlass_int8_selected_config", None)
    if binding is None or not callable(select) or dtype not in backend.DTYPE_TO_CODE:
        return None
    m, k = q.shape
    n = w.shape[0]
    code = backend.DTYPE_TO_CODE[dtype]
    key = (q.get_device(), m, n, k, code)
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(q.device)
        with _lock:
            if key in _tiles and _tiles[key] is None:
                _tiles.move_to_end(key)
                return None
            out = aligned(torch.empty((m, n), device=q.device, dtype=dtype))
            wrap = backend._wrap_for_dlpack
            operands = (*gemm_operands(q, w, rows, scale), out)

            def launch(config):
                # nanobind consumes each DLPack capsule exactly once.
                try:
                    return binding(*(wrap(v) for v in operands), code, config, stream.cuda_stream)
                except (TypeError, NotImplementedError):
                    return False
                except RuntimeError as exc:
                    from .fast_krea2 import _kernel_refusal
                    if _kernel_refusal(exc):
                        return False
                    raise

            if key not in _tiles:
                try:
                    selected = select(m, n, k)
                except (TypeError, NotImplementedError):
                    selected = -1
                configs = tuple(dict.fromkeys((selected, 0, 1, 13)))
                winner = _choose_tile(configs, launch, stream) if selected >= 0 else None
                # A fresh entry has a distinct identity even if the tile ID repeats.
                _tiles[key] = (winner,) if winner is not None else None
                if len(_tiles) > 256:
                    _tiles.popitem(last=False)
            entry = _tiles[key]
            _tiles.move_to_end(key)
        if entry is not None and launch(entry[0]):
            return out
        with _lock:
            if entry is not None and _tiles.get(key) is entry:
                _tiles[key] = None
        return None


def residual_gemm(backend, q, w, rows, scale, bias, residual, gate):
    binding = _binding(backend, "cutlass_int8_dequant_residual", q, w)
    if (binding is None or residual.dtype not in backend.DTYPE_TO_CODE
            or not all(callable(getattr(backend, name, None)) for name in ("_gemm_vector_arg", "_empty_cuda_tensor"))):
        return None
    dtype, device = residual.dtype, q.device
    bias = (backend._empty_cuda_tensor(device, dtype) if bias is None
            else backend._gemm_vector_arg(bias, device, dtype))
    gate = backend._gemm_vector_arg(gate.reshape(-1), device, dtype)
    out = aligned(torch.empty_like(residual))
    wrap = backend._wrap_for_dlpack
    args = (*gemm_operands(q, w, rows, scale), aligned(bias), aligned(gate), aligned(residual), out)
    with torch.cuda.device(device):
        used = binding(*(wrap(t) for t in args), backend.DTYPE_TO_CODE[dtype],
                       torch.cuda.current_stream(device).cuda_stream)
    return out if used else None
