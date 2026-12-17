# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""HIP support for the CUDA device branches of the geometry native snippets.

The snippets guard their device code with ``#if defined(__CUDA_ARCH__)`` and use the
CUDA warp-synchronous intrinsics with 32-bit lane masks. On a HIP device the CPU
branch would be compiled instead, which reports a single lane while the kernels are
still launched with one thread per lane. :func:`func_native` extends each guard to
HIP device compilation and maps the intrinsics onto HIP's mask-free ones. The mapping
assumes 32-lane wavefronts, as the snippets do.

On CUDA and on the CPU the preprocessed snippet is unchanged.
"""

import warp as wp

_CUDA_GUARD = "#if defined(__CUDA_ARCH__)"
_DEVICE_GUARD = "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)"

_PROLOGUE = r"""
#if defined(__HIP_DEVICE_COMPILE__)
#define __ballot_sync(mask, predicate) ((unsigned int)(__ballot(predicate) & (mask)))
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__)
#define __frsqrt_rn(value) (1.0f / sqrtf(value))
#endif
"""

_EPILOGUE = r"""
#if defined(__HIP_DEVICE_COMPILE__)
#undef __ballot_sync
#undef __shfl_sync
#undef __shfl_xor_sync
#undef __frsqrt_rn
#endif
"""


def hip_snippet(snippet: str) -> str:
    """Return ``snippet`` with its CUDA device branches enabled for HIP."""
    if _CUDA_GUARD not in snippet:
        return snippet
    return _PROLOGUE + snippet.replace(_CUDA_GUARD, _DEVICE_GUARD) + _EPILOGUE


def func_native(snippet: str):
    """:func:`warp.func_native` for snippets whose device code is CUDA-only.

    Apply it as ``@_hip.func_native(...)``: Warp recognizes a native function with a
    return value by a decorator that is an attribute named ``func_native``.
    """
    return wp.func_native(hip_snippet(snippet))
