"""StyleGAN2's two custom ops: compiled CUDA kernels, or a pure-PyTorch fallback.

The kernels (``*_cuda.py``, from rosinality's stylegan2-pytorch) are built with nvcc at
import time. On a machine without nvcc the pure-PyTorch versions (``fused_act.py``,
``upfirdn2d.py``) are used instead: the forward pass is bit-identical and gradients agree
to ~1e-11, but decoding is ~2.8x slower and needs ~2x the memory.

Selected with IALS_STYLEGAN2_OP:
    auto (default)  compile; fall back to PyTorch with a warning if that fails
    cuda            compile; raise if that fails
    native          do not compile
"""

import os
import warnings

_ENV = "IALS_STYLEGAN2_OP"
_want = os.environ.get(_ENV, "auto").strip().lower()
if _want not in ("auto", "cuda", "native"):
    raise ValueError(f"{_ENV} must be auto|cuda|native, got {_want!r}")

BACKEND = "native"
if _want != "native":
    try:
        from .fused_act_cuda import FusedLeakyReLU, fused_leaky_relu
        from .upfirdn2d_cuda import upfirdn2d

        BACKEND = "cuda"
    except Exception as exc:
        if _want == "cuda":
            raise RuntimeError(f"{_ENV}=cuda but the StyleGAN2 CUDA ops failed to build") from exc
        warnings.warn(
            f"StyleGAN2 CUDA ops unavailable, using the pure-PyTorch fallback (~2.8x slower). "
            f"({type(exc).__name__}: {str(exc)[:200]})",
            RuntimeWarning,
            stacklevel=2,
        )

if BACKEND == "native":
    from .fused_act import FusedLeakyReLU, fused_leaky_relu
    from .upfirdn2d import upfirdn2d

__all__ = ["BACKEND", "FusedLeakyReLU", "fused_leaky_relu", "upfirdn2d"]
