# Copyright 2026, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from math import gcd


def autoselect_kernel(target_size: list[int]) -> list[int]:
    """Choose seed dimensions for an exact power-of-two upsampling schedule.

    The selected kernel has the same aspect ratio as ``target_size``. Each
    target axis is an integer power-of-two multiple of its corresponding
    kernel axis, with at least one upsampling stage. Among valid choices, the
    average kernel dimension is chosen to be closest to four.
    """
    if len(target_size) not in (2, 3):
        raise ValueError(f"target_size must contain two or three dimensions, got {len(target_size)}")
    if any(not isinstance(size, int) or isinstance(size, bool) for size in target_size):
        raise TypeError(f"target_size dimensions must be integers, got {target_size}")
    if any(size <= 0 for size in target_size):
        raise ValueError(f"target_size dimensions must be positive, got {target_size}")

    common_size = gcd(*target_size)
    upsample_factors = []
    factor = 2
    while factor <= common_size:
        if common_size % factor == 0:
            upsample_factors.append(factor)
        factor *= 2

    if not upsample_factors:
        raise ValueError(
            f"Cannot autoselect a kernel for target size {target_size}: "
            "dimensions must share a power-of-two factor of at least 2"
        )

    upsample_factor = min(
        upsample_factors,
        key=lambda candidate: (
            abs(sum(size // candidate for size in target_size) / len(target_size) - 4),
            candidate,
        ),
    )
    return [size // upsample_factor for size in target_size]
