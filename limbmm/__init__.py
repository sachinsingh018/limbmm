"""limbmm: fast batched double-precision matrix multiply for GPUs with slow FP64."""
import ctypes
import os

__version__ = "0.1.0"
__all__ = ["matmul"]
_lib = None


def _load():
    global _lib
    if _lib is None:
        path = os.path.join(os.path.dirname(__file__), "liblimbmm.so")
        if not os.path.exists(path):
            raise ImportError("limbmm was installed without its GPU library. Reinstall it on a machine that has nvcc (the CUDA Toolkit).")
        lib = ctypes.CDLL(path)
        i, l, d, p = ctypes.c_int, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
        lib.limbmm_dgemm.argtypes = [i, i, i, d, p, l, l, l, p, l, l, l, d, p, l, l, l, l, i, p]
        lib.limbmm_dgemm.restype = i
        lib.limbmm_error.restype = ctypes.c_char_p
        lib.limbmm_force.argtypes = [i]
        _lib = lib
    return _lib


def _call(M, N, K, alpha, a, b, beta, c, batch, device, stream):
    """a, b and c are (pointer, row stride, column stride, batch stride), strides counted in doubles."""
    lib = _load()
    if lib.limbmm_dgemm(M, N, K, alpha, *a, *b, beta, *c, batch, device, stream):
        raise RuntimeError("limbmm: " + lib.limbmm_error().decode())


def _shapes(a, b):
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("both inputs need at least 2 dimensions")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(f"inner sizes differ: {tuple(a.shape)} @ {tuple(b.shape)}")
    return a.shape[-2], b.shape[-1], a.shape[-1]


def _no_shared_cells(shape, strides):
    if any(n > 1 and s == 0 for n, s in zip(shape, strides)):
        raise ValueError("out has cells that share memory (for example an expanded tensor)")


def _torch(a, b, alpha, beta, out):
    import torch
    for x in (a, b) + (() if out is None else (out,)):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float64 or x.device.type != "cuda" or x.device != a.device:
            raise TypeError("all tensors must be float64 and on the same CUDA device")
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad or (out is not None and out.requires_grad)):
        raise RuntimeError("limbmm has no gradients yet. Call it inside torch.no_grad(), or use torch.matmul here.")
    M, N, K = _shapes(a, b)
    lead = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    shape = (*lead, M, N)
    count = lead.numel()
    if out is None:
        if beta != 0:
            raise ValueError("beta needs out")
        out = torch.empty(shape, dtype=torch.float64, device=a.device)
    elif tuple(out.shape) != shape:
        raise ValueError(f"out has shape {tuple(out.shape)}, expected {shape}")
    if out.is_neg():
        raise ValueError("out must be a normal tensor, not a lazy negative view")
    _no_shared_cells(out.shape, out.stride())
    flat = lambda x, r, c: x.resolve_neg().expand(*lead, r, c).reshape(count, r, c)
    fa, fb = flat(a, M, K), flat(b, K, N)
    try:
        fc = out.view(count, M, N)
    except RuntimeError:  # batch dimensions with gaps: work in a packed copy, then write it back
        fc = out.reshape(count, M, N)
    arg = lambda x: (x.data_ptr(), x.stride(1), x.stride(2), x.stride(0))
    with torch.no_grad():
        _call(M, N, K, alpha, arg(fa), arg(fb), beta, arg(fc), fc.shape[0], a.device.index, torch.cuda.current_stream(a.device).cuda_stream)
        if fc.data_ptr() != out.data_ptr():
            out.copy_(fc.view(shape))
    return out


def _cupy(a, b, alpha, beta, out):
    if not hasattr(b, "device"):
        raise TypeError("all arrays must be float64 and on the same GPU")
    with a.device:  # new arrays and the stream must belong to the GPU that holds the data
        return _cupy_here(a, b, alpha, beta, out)


def _cupy_here(a, b, alpha, beta, out):
    import cupy as cp
    import numpy as np
    for x in (a, b) + (() if out is None else (out,)):
        if not isinstance(x, cp.ndarray) or x.dtype != cp.float64 or x.device != a.device:
            raise TypeError("all arrays must be float64 and on the same GPU")
    M, N, K = _shapes(a, b)
    lead = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    shape = (*lead, M, N)
    count = 1
    for n in lead:
        count *= n
    if out is None:
        if beta != 0:
            raise ValueError("beta needs out")
        out = cp.empty(shape, dtype=cp.float64)
    elif out.shape != shape:
        raise ValueError(f"out has shape {out.shape}, expected {shape}")
    flat = lambda x, r, c: cp.broadcast_to(x, (*lead, r, c)).reshape(count, r, c)
    fa, fb = flat(a, M, K), flat(b, K, N)
    _no_shared_cells(out.shape, out.strides)
    fc = out.reshape(count, M, N)  # a packed copy when the batch dimensions have gaps
    if any(s % 8 for x in (fa, fb, fc) for s in x.strides):
        raise ValueError("array strides must be whole numbers of float64 values")
    arg = lambda x: (x.data.ptr, x.strides[1] // 8, x.strides[2] // 8, x.strides[0] // 8)
    _call(M, N, K, alpha, arg(fa), arg(fb), beta, arg(fc), count, a.device.id, cp.cuda.get_current_stream().ptr)
    if fc.data.ptr != out.data.ptr:
        out[...] = fc.reshape(shape)
    return out


def matmul(a, b, *, alpha=1.0, beta=0.0, out=None):
    """alpha * (a @ b) + beta * out for float64 PyTorch CUDA tensors or CuPy arrays.

    Batch dimensions broadcast as in torch.matmul. out must not overlap a or b.

    Not a drop-in replacement on badly scaled data: when a row of a or a column of b mixes huge and
    tiny values, the tiny ones lose digits. The README has the exact error bound.
    """
    kind = type(a).__module__.split(".")[0]
    if kind == "torch":
        return _torch(a, b, float(alpha), float(beta), out)
    if kind == "cupy":
        return _cupy(a, b, float(alpha), float(beta), out)
    raise TypeError("limbmm.matmul takes PyTorch CUDA tensors or CuPy arrays")
