# Copyright 2026, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

from professor.kernel_selection import autoselect_kernel, resolve_kernel_schedule


@pytest.mark.parametrize(
    ("target_size", "expected_kernel"),
    [
        ([192, 192], [3, 3]),
        ([768, 256], [6, 2]),
        ([512, 256, 128], [8, 4, 2]),
    ],
)
def test_autoselect_kernel_uses_shared_power_of_two_factor(target_size, expected_kernel):
    kernel = autoselect_kernel(target_size)

    assert kernel == expected_kernel
    ratios = [size // kernel_size for size, kernel_size in zip(target_size, kernel, strict=True)]
    assert len(set(ratios)) == 1
    assert ratios[0] >= 2
    assert ratios[0] & (ratios[0] - 1) == 0


@pytest.mark.parametrize("target_size", [[127, 127], [127, 63, 31]])
def test_autoselect_kernel_rejects_shapes_without_shared_upsampling_factor(target_size):
    with pytest.raises(ValueError, match="power-of-two factor of at least 2"):
        autoselect_kernel(target_size)


@pytest.mark.parametrize("target_size", [[], [8], [8, 8, 8, 8]])
def test_autoselect_kernel_requires_two_or_three_dimensions(target_size):
    with pytest.raises(ValueError, match="two or three dimensions"):
        autoselect_kernel(target_size)


@pytest.mark.parametrize("target_size", [[8, 0], [-4, 8]])
def test_autoselect_kernel_rejects_nonpositive_dimensions(target_size):
    with pytest.raises(ValueError, match="must be positive"):
        autoselect_kernel(target_size)


def test_autoselect_kernel_rejects_noninteger_dimensions():
    with pytest.raises(TypeError, match="must be integers"):
        autoselect_kernel([8, 4.0])


@pytest.mark.parametrize(
    ("seed_size", "im_size", "target_size", "expected"),
    [
        ((6, 2), 768, (768, 256), (128, 7, (768, 256))),
        ((8, 4, 2), 512, (512, 256, 128), (64, 6, (512, 256, 128))),
        ((4, 4), 256, (256, None), (64, 6, (256, 256))),
    ],
)
def test_resolve_kernel_schedule_returns_exact_scale_and_output(seed_size, im_size, target_size, expected):
    schedule = resolve_kernel_schedule(seed_size, im_size, target_size)

    assert (schedule.scale_factor, schedule.n_stages, schedule.output_size) == expected


@pytest.mark.parametrize(
    ("seed_size", "im_size", "target_size", "message"),
    [
        ((4, 4), 256, (256, 128), "does not match target_size"),
        ((4, 4), 10, None, "must be divisible by the largest seed dimension"),
        ((4, 4), 12, None, "power of 2 with at least one upscaling stage"),
        ((4, 4), 4, None, "power of 2 with at least one upscaling stage"),
        ((4, 0), 256, None, "seed_size dimensions must be positive"),
        ((4, 4), 256, (256,), "must contain 2 dimensions"),
    ],
)
def test_resolve_kernel_schedule_rejects_invalid_or_inexact_sizes(seed_size, im_size, target_size, message):
    with pytest.raises(ValueError, match=message):
        resolve_kernel_schedule(seed_size, im_size, target_size)


def test_resolve_kernel_schedule_rejects_noninteger_seed_dimensions():
    with pytest.raises(TypeError, match="seed_size dimensions must be integers"):
        resolve_kernel_schedule((4, 2.0), 256)
