# Copyright 2026, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import torch

from professor.layers import UpscaleBlock2D, UpscaleBlock2DSpectral, UpscaleBlock3D, UpscaleBlock3DSpectral
from professor.torch_models import build_generator


def test_upscale_block_2d_residual_transpose_requires_matching_output_size():
    with pytest.raises(ValueError, match="requires kernel_size - upscale_factor to be even"):
        UpscaleBlock2D(
            3,
            5,
            kernel_size=3,
            upscale_factor=2,
            residual=True,
            upscale_type="transpose",
        )


def test_upscale_block_2d_residual_transpose_valid_shape():
    block = UpscaleBlock2D(
        3,
        5,
        kernel_size=4,
        upscale_factor=2,
        residual=True,
        upscale_type="transpose",
    )

    output = block(torch.rand(2, 3, 7, 9))

    assert output.shape == (2, 5, 14, 18)


def test_upscale_block_2d_non_residual_nearest_has_no_skip_parameters():
    block = UpscaleBlock2D(
        3,
        5,
        kernel_size=3,
        residual=False,
        upscale_type="nearest",
    )

    output = block(torch.rand(2, 3, 7, 9))

    assert block.skip is None
    assert not any(name.startswith("skip.") for name, _ in block.named_parameters())
    assert output.shape == (2, 5, 14, 18)


def test_upscale_block_3d_residual_transpose_requires_matching_output_size():
    with pytest.raises(ValueError, match="requires kernel_size - upscale_factor to be even"):
        UpscaleBlock3D(
            3,
            5,
            kernel_size=3,
            upscale_factor=2,
            residual=True,
            upscale_type="transpose",
        )


def test_upscale_block_3d_residual_transpose_valid_shape():
    block = UpscaleBlock3D(
        3,
        5,
        kernel_size=4,
        upscale_factor=2,
        residual=True,
        upscale_type="transpose",
    )

    output = block(torch.rand(2, 3, 4, 5, 6))

    assert output.shape == (2, 5, 8, 10, 12)


def test_upscale_block_3d_non_residual_nearest_has_no_skip_parameters():
    block = UpscaleBlock3D(
        3,
        5,
        kernel_size=3,
        residual=False,
        upscale_type="nearest",
    )

    output = block(torch.rand(2, 3, 4, 5, 6))

    assert block.skip is None
    assert not any(name.startswith("skip.") for name, _ in block.named_parameters())
    assert output.shape == (2, 5, 8, 10, 12)


@pytest.mark.parametrize(
    ("block_type", "spatial_shape"),
    [(UpscaleBlock2DSpectral, (7, 9)), (UpscaleBlock3DSpectral, (4, 5, 6))],
    ids=["2d", "3d"],
)
@pytest.mark.parametrize(
    ("upscale_type", "residual"),
    [("transpose", True), ("nearest", False), ("linear", True)],
    ids=["residual-transpose", "non-residual-nearest", "residual-linear"],
)
def test_spectral_upscale_block(block_type, spatial_shape, upscale_type, residual):
    block = block_type(
        3,
        5,
        num_modes=(2,) * len(spatial_shape),
        upscale_factor=2,
        residual=residual,
        upscale_type=upscale_type,
    )

    output = block(torch.rand(2, 3, *spatial_shape))

    assert output.shape == (2, 5, *(2 * size for size in spatial_shape))
    assert (block.skip is not None) == residual
    assert any(name.startswith("skip.") for name, _ in block.named_parameters()) == residual


@pytest.mark.parametrize(
    ("generator_type", "dense_block", "spectral_block"),
    [
        ("2D-spectral", UpscaleBlock2D, UpscaleBlock2DSpectral),
        ("3D-spectral", UpscaleBlock3D, UpscaleBlock3DSpectral),
    ],
)
@pytest.mark.parametrize("im_size", [64, 128])
def test_spectral_generator_upscale_schedule(generator_type, dense_block, spectral_block, im_size):
    model = build_generator(generator_type, im_size=im_size, min_features=2, max_features=4, x_kernel=8)

    # The short axis starts at 4 while the long axis starts at 8.
    # Middle blocks at short-axis sizes 4, 8, and 16 use dense convolutions.
    expected = [dense_block, dense_block, dense_block]
    if im_size == 128:
        expected.append(spectral_block)  # Additional middle block at short-axis size 32.
    expected.append(spectral_block)  # Final upscaler for either image size.

    blocks = [type(layer) for layer in model.main if isinstance(layer, (dense_block, spectral_block))]
    assert blocks == expected
