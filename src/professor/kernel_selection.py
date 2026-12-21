# Copyright 2026, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from collections.abc import Sequence
from math import gcd
from numbers import Integral
from typing import NamedTuple


class KernelSchedule(NamedTuple):
    """Exact isotropic upscaling schedule for a seed kernel."""

    scale_factor: int
    n_stages: int
    output_size: tuple[int, ...]


def resolve_kernel_schedule(
    seed_size: Sequence[int],
    im_size: int,
    target_size: Sequence[int | None] | None = None,
) -> KernelSchedule:
    """Validate a seed kernel and return its exact power-of-two output schedule.

    ``im_size`` is the output length of the largest seed axis. Dimension order is
    preserved, so callers may pass ``(y, x)`` or ``(x, y, z)`` as appropriate.
    ``target_size`` may contain ``None`` for axes that do not need validation.
    """
    if len(seed_size) not in (2, 3):
        raise ValueError(f"seed_size must contain two or three dimensions, got {len(seed_size)}")
    if any(not isinstance(size, Integral) or isinstance(size, bool) for size in seed_size):
        raise TypeError(f"seed_size dimensions must be integers, got {seed_size}")
    if any(size <= 0 for size in seed_size):
        raise ValueError(f"seed_size dimensions must be positive, got {seed_size}")
    if not isinstance(im_size, Integral) or isinstance(im_size, bool):
        raise TypeError(f"im_size must be an integer, got {im_size}")
    if im_size <= 0:
        raise ValueError(f"im_size must be positive, got {im_size}")

    if target_size is not None:
        if len(target_size) != len(seed_size):
            raise ValueError(
                f"target_size must contain {len(seed_size)} dimensions to match seed_size, got {len(target_size)}"
            )
        if any(size is not None and (not isinstance(size, Integral) or isinstance(size, bool)) for size in target_size):
            raise TypeError(f"target_size dimensions must be integers or None, got {target_size}")
        if any(size is not None and size <= 0 for size in target_size):
            raise ValueError(f"target_size dimensions must be positive when specified, got {target_size}")

    seed_size = tuple(int(size) for size in seed_size)
    im_size = int(im_size)
    if target_size is not None:
        target_size = tuple(None if size is None else int(size) for size in target_size)

    max_kernel = max(seed_size)
    if im_size % max_kernel != 0:
        raise ValueError(f"im_size ({im_size}) must be divisible by the largest seed dimension ({max_kernel})")

    scale_factor = im_size // max_kernel
    if scale_factor < 2 or (scale_factor & (scale_factor - 1)) != 0:
        raise ValueError(
            f"im_size ({im_size}) must be the largest seed dimension ({max_kernel}) times "
            "a power of 2 with at least one upscaling stage"
        )

    output_size = tuple(int(size) * int(scale_factor) for size in seed_size)
    if target_size is not None:
        for output_axis, target_axis in zip(output_size, target_size, strict=True):
            if target_axis is not None and output_axis != target_axis:
                shape_mismatch = ""
                if all(size is not None for size in target_size):
                    output_description = " x ".join(str(size) for size in output_size)
                    target_description = " x ".join(str(size) for size in target_size)
                    shape_mismatch = (
                        f"{output_description} output, but the fields are {target_description}; "
                    )
                details = (
                    f"seed_size {seed_size} with im_size {im_size} produces {output_size}, "
                    f"which does not match target_size {target_size}"
                )
                raise ValueError(shape_mismatch + details)

    return KernelSchedule(
        scale_factor=scale_factor,
        n_stages=scale_factor.bit_length() - 1,
        output_size=output_size,
    )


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
