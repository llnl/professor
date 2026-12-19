# Copyright 2025, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Initially written by Tom Stitt stitt4@llnl.gov
# Heavily modified by Charles Jekel jekel1@llnl.gov
import torch
import torch.nn as nn
import numpy as np
from torchlayers.upsample import ConvPixelShuffle  # type: ignore[import-untyped]
from typing import cast, Dict, Iterable, Optional, Sequence, Union
from professor.layers import AddCoords, ResBlock, UpscaleBlock2D, UpscaleBlock3D, UpscaleBlock3DSpectral


class RB(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-torch.square(x))


# this stuff is from the pytroch dcgan tutorial
# https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
# initialize all weightto mean=0, stdev=0.2
def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if classname.find("Conv") != -1 and classname != "ConvAutoencoder":
        nn.init.normal_(cast(torch.Tensor, m.weight.data), 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(cast(torch.Tensor, m.weight.data), 1.0, 0.02)
        nn.init.constant_(cast(torch.Tensor, m.bias.data), 0)


def _build_middle_layer_schedule(
    im_size: int, input_size: Iterable[int], input_features: int, min_features: int
) -> tuple[list[int], list[int], list[int]]:
    """
    Helper function to build input features, output features, and current size for
    the middle layers of a network
    """
    min_axis = min(input_size)
    n_layers = int(np.ceil(np.log2(im_size // (2 * min_axis))))

    f_back = [min(input_features, min_features * 2**ii) for ii in range(n_layers + 1)]
    f_back[-1] = input_features
    f_forward = f_back[::-1]
    layer_input_features = f_forward[:-1]
    layer_output_features = f_forward[1:]
    layer_min_axis = [min_axis * 2**ii for ii in range(n_layers)]

    return layer_input_features, layer_output_features, layer_min_axis


def build_activation(activation_name: str) -> nn.Module:
    """
    Build an instance of an activation layer by name
    """
    if activation_name == "SoftSign":
        activation_name = "Softsign"

    activation_type = getattr(nn, activation_name, None)
    if activation_type is None:
        raise Exception(f"Could not find target activation function: {activation_name}")

    kwargs = {}
    if activation_name in ["ReLU", "Mish", "SiLU", "SELU", "LeakyReLU", "ELU"]:
        kwargs["inplace"] = True

    return activation_type(**kwargs)


class GeneratorTwo(nn.Module):
    def __init__(
        self,
        input_size: int,
        n_pixels: int,
        n_channels: int,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
    ) -> None:
        super(GeneratorTwo, self).__init__()
        n_pixels_8 = n_pixels // 8
        max_features_2 = max_features // 2
        max_features_4 = max_features // 4
        layers = (
            first_layer,
            nn.Linear(input_size, n_pixels_8 * n_pixels_8 * max_features, bias=False),
            nn.BatchNorm1d(n_pixels_8 * n_pixels_8 * max_features),
            nn.LeakyReLU(),
            nn.Unflatten(1, (max_features, n_pixels_8, n_pixels_8)),
            nn.ConvTranspose2d(max_features, max_features_2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(max_features_2),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(max_features_2, max_features_4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(max_features_4),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(max_features_4, n_channels, 4, stride=2, padding=1, bias=False),
            last_layer,
        )
        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class GeneratorOO(nn.Module):
    def __init__(
        self,
        input_size: int,
        n_pixels: int,
        n_channels: int,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        activation: nn.Module = nn.LeakyReLU(),
    ) -> None:
        super(GeneratorOO, self).__init__()
        self.n_pixels_8: int = n_pixels // 8
        self.max_features_2: int = max_features // 2
        self.max_features_4: int = max_features // 4
        self.max_features: int = max_features
        self.n_pixels: int = n_pixels
        self.n_channels: int = n_channels
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer
        self.activation: nn.Module = activation
        self.lin1: nn.Linear = nn.Linear(input_size, self.n_pixels_8 * self.n_pixels_8 * max_features, bias=False)
        self.bn1: nn.BatchNorm1d = nn.BatchNorm1d(self.n_pixels_8 * self.n_pixels_8 * max_features)
        self.conv1: nn.ConvTranspose2d = nn.ConvTranspose2d(
            max_features, self.max_features_2, 4, stride=2, padding=1, bias=False
        )
        self.bn2: nn.BatchNorm2d = nn.BatchNorm2d(self.max_features_2)
        self.conv2: nn.ConvTranspose2d = nn.ConvTranspose2d(
            self.max_features_2, self.max_features_4, 4, stride=2, padding=1, bias=False
        )
        self.bn3: nn.BatchNorm2d = nn.BatchNorm2d(self.max_features_4)
        self.conv3: nn.ConvTranspose2d = nn.ConvTranspose2d(
            self.max_features_4, n_channels, 4, stride=2, padding=1, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first_layer(x)
        x = self.activation(self.bn1(self.lin1(x)))
        x = x.view(-1, self.max_features, self.n_pixels_8, self.n_pixels_8)
        x = self.activation(self.bn2(self.conv1(x)))
        x = self.activation(self.bn3(self.conv2(x)))
        x = self.last_layer(self.conv3(x))
        return x


class Generator(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        y_kernel: int = 4,
        x_kernel: int = 4,
        act_fun: str = "ReLU",
        last_bias: bool = False,
        **_,
    ) -> None:
        super(Generator, self).__init__()
        self.activation_functions: Dict[str, nn.Module] = {
            "ReLU": nn.ReLU(inplace=True),
            "Tanh": nn.Tanh(),
            "Softplus": nn.Softplus(),
            "SoftSign": nn.Softsign(),
            "Mish": nn.Mish(inplace=True),
            "SiLU": nn.SiLU(inplace=True),
            "GELU": nn.GELU(),
            "CELU": nn.SELU(inplace=True),
            "LeakyReLU": nn.LeakyReLU(inplace=True),
            "ELU": nn.ELU(inplace=True),
        }
        activation_function = self.activation_functions[act_fun]
        self.use_batch_norm: bool = use_batch_norm
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer
        # some possible last layers include
        # nn.Tanh()
        # nn.Identity()
        # nn.ReLU(True)
        # RB()
        n_layers = np.log2(im_size) - 1
        if np.floor(n_layers) != n_layers:
            print("warning: output_size ({im_size}) is not a power of 2")
        n_layers = int(np.floor(n_layers))

        l1_out_features = np.minimum(min_features * 2**n_layers, max_features)
        first_kernel = (y_kernel, x_kernel)
        max_kernel = max(first_kernel)
        if self.use_batch_norm:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose2d(input_size, l1_out_features, first_kernel, 1, 0, bias=False),
                nn.BatchNorm2d(l1_out_features),
                activation_function,
            )
        else:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose2d(input_size, l1_out_features, first_kernel, 1, 0, bias=False),
                activation_function,
            )
        target_image = im_size // 2
        middle_layers = ()
        out_features = min_features
        while target_image > max_kernel:
            target_image = target_image // 2
            if out_features * 2 <= l1_out_features:
                in_features = out_features * 2
            else:
                in_features = out_features
            if self.use_batch_norm:
                middle_layers = (
                    nn.ConvTranspose2d(in_features, out_features, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(out_features),
                    activation_function,
                ) + middle_layers
            else:
                middle_layers = (
                    nn.ConvTranspose2d(in_features, out_features, 4, 2, 1, bias=False),
                    activation_function,
                ) + middle_layers
            out_features = in_features

        layers = (
            layer_1
            + middle_layers
            + (
                nn.ConvTranspose2d(min_features, num_channels, 4, 2, 1, bias=last_bias),
                # Hardtanh and (None) also seem to work well
                self.last_layer,
            )
        )

        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class Generator2D(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        y_kernel: int = 4,
        x_kernel: int = 4,
        act_fun: str = "ReLU",
        upscale_type: str = "nearest",
        residual: bool = False,
        last_bias: bool = False,
        y_pixels: Optional[int] = None,
        x_pixels: Optional[int] = None,
        **_,
    ) -> None:
        super().__init__()

        # Validate the requested kernel size before constructing the model
        first_kernel = (y_kernel, x_kernel)
        max_kernel = max(first_kernel)
        if any(kernel <= 0 for kernel in first_kernel):
            raise ValueError(f"y_kernel and x_kernel must be positive, got {first_kernel}")
        if im_size <= 0:
            raise ValueError(f"im_size must be positive, got {im_size}")

        if im_size % max_kernel != 0:
            raise ValueError(f"im_size ({im_size}) must be divisible by max(y_kernel, x_kernel) ({max_kernel})")

        scale_factor = im_size // max_kernel
        if scale_factor < 2 or (scale_factor & (scale_factor - 1)) != 0:
            raise ValueError(
                f"im_size ({im_size}) must be max(y_kernel, x_kernel) ({max_kernel}) times "
                "a power of 2 with at least one upscaling stage"
            )

        n_stages = scale_factor.bit_length() - 1
        output_shape = (y_kernel * scale_factor, x_kernel * scale_factor)
        field_y = output_shape[0]
        field_x = output_shape[1]
        if y_pixels is not None:
            field_y = y_pixels
        if x_pixels is not None:
            field_x = x_pixels
        field_shape = (field_y, field_x)
        if output_shape != field_shape:
            raise ValueError(
                f"y_kernel, x_kernel ({y_kernel}, {x_kernel}) give a "
                f"{output_shape[0]} x {output_shape[1]} output, but the fields are "
                f"{field_shape[0]} x {field_shape[1]}: the kernels need the fields' aspect ratio"
            )

        features = [int(min(min_features * 2 ** (n_stages - 1 - stage), max_features)) for stage in range(n_stages)]
        l1_out_features = features[0]

        # Build the first layers
        layers: list[nn.Module] = [first_layer]
        reshape_layers: list[nn.Module] = [
            nn.ConvTranspose2d(input_size, l1_out_features, first_kernel, 1, 0, bias=False)
        ]
        if use_batch_norm:
            reshape_layers.append(nn.BatchNorm2d(l1_out_features))
        reshape_layers.append(build_activation(act_fun))
        layers.append(nn.Sequential(*reshape_layers))

        # Build middle layers
        upscale_kernel_size = 3
        if upscale_type == "transpose":
            upscale_kernel_size = 4

        for in_features, out_features in zip(features[:-1], features[1:], strict=True):
            layers.append(
                UpscaleBlock2D(
                    in_features,
                    out_features,
                    kernel_size=upscale_kernel_size,
                    bias=False,
                    batch_norm=use_batch_norm,
                    upscale_type=upscale_type,
                    activation_function=build_activation(act_fun),
                    residual=residual,
                )
            )

        layers.append(
            UpscaleBlock2D(
                features[-1],
                num_channels,
                kernel_size=upscale_kernel_size,
                bias=last_bias,
                batch_norm=False,
                upscale_type=upscale_type,
                residual=False,
            )
        )
        layers.append(last_layer)

        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class Generator3D(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        z_kernel: int = 4,
        y_kernel: int = 4,
        x_kernel: int = 4,
        upscale_type: str = "nearest",
        act_fun: str = "ReLU",
        last_bias: bool = False,
    ) -> None:
        """
        Generator that uses a dense 3D generator to estimate a 3D field.
        """
        super(Generator3D, self).__init__()
        self.activation_functions: Dict[str, nn.Module] = {
            "ReLU": nn.ReLU(inplace=True),
            "Tanh": nn.Tanh(),
            "Softplus": nn.Softplus(),
            "SoftSign": nn.Softsign(),
            "Mish": nn.Mish(inplace=True),
            "SiLU": nn.SiLU(inplace=True),
            "GELU": nn.GELU(),
            "CELU": nn.SELU(inplace=True),
            "LeakyReLU": nn.LeakyReLU(inplace=True),
            "ELU": nn.ELU(inplace=True),
        }
        activation_function = self.activation_functions[act_fun]
        self.use_batch_norm: bool = use_batch_norm
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer
        # some possible last layers include
        # nn.Tanh()
        # nn.Identity()
        # nn.ReLU(True)
        # RB()
        n_layers = np.log2(im_size) - 1
        if np.floor(n_layers) != n_layers:
            print("warning: output_size ({im_size}) is not a power of 2")
        n_layers = int(np.floor(n_layers))

        l1_out_features = np.minimum(min_features * 2**n_layers, max_features)
        first_kernel = (z_kernel, y_kernel, x_kernel)
        max_kernel = max(first_kernel)
        if self.use_batch_norm:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose3d(input_size, l1_out_features, first_kernel, 1, 0, bias=False),
                nn.BatchNorm3d(l1_out_features),
                activation_function,
            )
        else:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose3d(input_size, l1_out_features, first_kernel, 1, 0, bias=False),
                activation_function,
            )
        target_image = im_size // 2
        middle_layers = ()
        out_features = min_features
        while target_image > max_kernel:
            target_image = target_image // 2
            if out_features * 2 <= l1_out_features:
                in_features = out_features * 2
            else:
                in_features = out_features
            if self.use_batch_norm:
                middle_layers = (
                    nn.ConvTranspose3d(in_features, out_features, 4, 2, 1, bias=False),
                    nn.BatchNorm3d(out_features),
                    activation_function,
                ) + middle_layers
            else:
                middle_layers = (
                    nn.ConvTranspose3d(in_features, out_features, 4, 2, 1, bias=False),
                    activation_function,
                ) + middle_layers
            out_features = in_features

        layers = (
            layer_1
            + middle_layers
            + (
                nn.ConvTranspose3d(min_features, num_channels, 4, 2, 1, bias=last_bias),
                # Hardtanh and (None) also seem to work well
                self.last_layer,
            )
        )

        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class Generator3DTriplane(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        intermediate_channels: int = 3,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        y_kernel: int = 4,
        x_kernel: int = 4,
        z_kernel: int = 4,
        upscale_type: str = "nearest",
        residual: bool = False,
        act_fun: str = "ReLU",
        last_bias: bool = False,
        x_pixels: Optional[int] = None,
        y_pixels: Optional[int] = None,
        z_pixels: Optional[int] = None,
        **_,
    ) -> None:
        """
        Generator that uses three 2D child generators and a
        fully-connected reconstruction network to estimate a 3D field.
        """
        super(Generator3DTriplane, self).__init__()

        if intermediate_channels == 0:
            intermediate_channels = num_channels

        kernels = (x_kernel, y_kernel, z_kernel)
        if any(kernel <= 0 for kernel in kernels):
            raise ValueError(f"x_kernel, y_kernel, and z_kernel must be positive, got {kernels}")
        if im_size <= 0:
            raise ValueError(f"im_size must be positive, got {im_size}")

        max_kernel = max(kernels)
        if im_size % max_kernel != 0:
            raise ValueError(
                f"im_size ({im_size}) must be divisible by max(x_kernel, y_kernel, z_kernel) ({max_kernel})"
            )

        scale_factor = im_size // max_kernel
        if scale_factor < 2 or (scale_factor & (scale_factor - 1)) != 0:
            raise ValueError(
                f"im_size ({im_size}) must be max(x_kernel, y_kernel, z_kernel) ({max_kernel}) times "
                "a power of 2 with at least one upscaling stage"
            )

        output_shape = tuple(kernel * scale_factor for kernel in kernels)
        field_x = output_shape[0]
        field_y = output_shape[1]
        field_z = output_shape[2]
        if x_pixels is not None:
            field_x = x_pixels
        if y_pixels is not None:
            field_y = y_pixels
        if z_pixels is not None:
            field_z = z_pixels
        field_shape = (field_x, field_y, field_z)
        if output_shape != field_shape:
            raise ValueError(
                f"x_kernel, y_kernel, z_kernel ({x_kernel}, {y_kernel}, {z_kernel}) give a "
                f"{output_shape[0]} x {output_shape[1]} x {output_shape[2]} output, but the fields are "
                f"{field_shape[0]} x {field_shape[1]} x {field_shape[2]}: the kernels need the fields' aspect ratio"
            )

        xz_im_size = max(x_kernel, z_kernel) * scale_factor
        yz_im_size = max(y_kernel, z_kernel) * scale_factor
        xy_im_size = max(x_kernel, y_kernel) * scale_factor

        # Each child returns a projection in the axis order consumed by forward.
        self.generator_x: Generator2D = Generator2D(
            input_size,
            yz_im_size,
            intermediate_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=y_kernel,
            x_kernel=z_kernel,
            upscale_type=upscale_type,
            act_fun=act_fun,
            last_bias=last_bias,
            residual=residual,
            y_pixels=y_pixels,
            x_pixels=z_pixels,
        )
        self.generator_y: Generator2D = Generator2D(
            input_size,
            xz_im_size,
            intermediate_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=x_kernel,
            x_kernel=z_kernel,
            upscale_type=upscale_type,
            act_fun=act_fun,
            last_bias=last_bias,
            residual=residual,
            y_pixels=x_pixels,
            x_pixels=z_pixels,
        )
        self.generator_z: Generator2D = Generator2D(
            input_size,
            xy_im_size,
            intermediate_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=x_kernel,
            x_kernel=y_kernel,
            upscale_type=upscale_type,
            act_fun=act_fun,
            last_bias=last_bias,
            residual=residual,
            y_pixels=x_pixels,
            x_pixels=y_pixels,
        )

        reconstruction_layers: list[nn.Module] = [
            nn.Conv3d(
                in_channels=3 * intermediate_channels,
                out_channels=3 * intermediate_channels,
                kernel_size=(3, 3, 3),
                padding="same",
            ),
        ]
        if use_batch_norm:
            reconstruction_layers.append(nn.BatchNorm3d(3 * intermediate_channels))
        reconstruction_layers.append(build_activation(act_fun))
        reconstruction_layers.append(
            nn.Conv3d(in_channels=3 * intermediate_channels, out_channels=num_channels, kernel_size=1)
        )
        if use_batch_norm:
            reconstruction_layers.append(nn.BatchNorm3d(num_channels))
        reconstruction_layers.append(build_activation(act_fun))

        self.reconstruction_layers = nn.Sequential(*reconstruction_layers)
        self.last_layer = last_layer

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Evaluate the three generators to get tensors of size
        # [B, C, Y, Z], [B, C, X, Z], and [B, C, X, Y]
        x = self.generator_x(input).unsqueeze(2)
        y = self.generator_y(input).unsqueeze(3)
        z = self.generator_z(input).unsqueeze(4)

        # Broadcast tensors to common shape of [B, C, X, Y, Z]
        Nb, Nc, _, Ny, Nz = x.shape
        _, _, Nx, _, _ = y.shape
        bx = torch.broadcast_to(x, (Nb, Nc, Nx, Ny, Nz))
        by = torch.broadcast_to(y, (Nb, Nc, Nx, Ny, Nz))
        bz = torch.broadcast_to(z, (Nb, Nc, Nx, Ny, Nz))

        a = torch.cat([bx, by, bz], dim=1)  # shape: (Nb, 3*Nc, Nx, Ny, Nz)
        b = self.reconstruction_layers(a)
        return self.last_layer(b)


class Generator3DSpectral(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        z_kernel: int = 4,
        y_kernel: int = 4,
        x_kernel: int = 4,
        n_modes: int = 8,
        upscale_type: str = "nearest",
        residual: bool = False,
        act_fun: str = "ReLU",
        last_bias: bool = False,
        x_pixels: Optional[int] = None,
        y_pixels: Optional[int] = None,
        z_pixels: Optional[int] = None,
        **_,
    ) -> None:
        """
        Generator that uses a dense 3D generator to estimate a 3D field.
        """
        super(Generator3DSpectral, self).__init__()
        self.use_batch_norm: bool = use_batch_norm
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer

        kernels = (x_kernel, y_kernel, z_kernel)
        if any(kernel <= 0 for kernel in kernels):
            raise ValueError(f"x_kernel, y_kernel, and z_kernel must be positive, got {kernels}")
        if im_size <= 0:
            raise ValueError(f"im_size must be positive, got {im_size}")

        max_kernel = max(kernels)
        if im_size % max_kernel != 0:
            raise ValueError(
                f"im_size ({im_size}) must be divisible by max(x_kernel, y_kernel, z_kernel) ({max_kernel})"
            )

        scale_factor = im_size // max_kernel
        if scale_factor < 2 or (scale_factor & (scale_factor - 1)) != 0:
            raise ValueError(
                f"im_size ({im_size}) must be max(x_kernel, y_kernel, z_kernel) ({max_kernel}) times "
                "a power of 2 with at least one upscaling stage"
            )

        n_stages = scale_factor.bit_length() - 1
        output_shape = tuple(kernel * scale_factor for kernel in kernels)
        field_x = output_shape[0]
        field_y = output_shape[1]
        field_z = output_shape[2]
        if x_pixels is not None:
            field_x = x_pixels
        if y_pixels is not None:
            field_y = y_pixels
        if z_pixels is not None:
            field_z = z_pixels
        field_shape = (field_x, field_y, field_z)
        if output_shape != field_shape:
            raise ValueError(
                f"x_kernel, y_kernel, z_kernel ({x_kernel}, {y_kernel}, {z_kernel}) give a "
                f"{output_shape[0]} x {output_shape[1]} x {output_shape[2]} output, but the fields are "
                f"{field_shape[0]} x {field_shape[1]} x {field_shape[2]}: the kernels need the fields' aspect ratio"
            )

        features = [int(min(min_features * 2 ** (n_stages - 1 - stage), max_features)) for stage in range(n_stages)]
        out_features = features[0]

        # Build first layers
        layers: list[nn.Module] = [self.first_layer]
        # Use seperable convlolutions for the first layers to limit the total mult-ads
        # reshape_layers: list[nn.Module] = [
        #     nn.ConvTranspose3d(input_size, out_features, layer_size, 1, 0, bias=False)
        # ]
        reshape_features = min(out_features, 3 * input_size)
        reshape_layers: list[nn.Module] = [
            nn.ConvTranspose3d(input_size, reshape_features, (x_kernel, 1, 1), 1, 0, bias=False),
            nn.ConvTranspose3d(reshape_features, reshape_features, (1, y_kernel, 1), 1, 0, bias=False),
            nn.ConvTranspose3d(reshape_features, reshape_features, (1, 1, z_kernel), 1, 0, bias=False),
            nn.ConvTranspose3d(reshape_features, out_features, (1, 1, 1), 1, 0, bias=False),
        ]
        if use_batch_norm:
            reshape_layers.append(nn.BatchNorm3d(out_features))
        reshape_layers.append(build_activation(act_fun))
        layers.append(nn.Sequential(*reshape_layers))

        # Build middle layers
        upscale_kernel_size = 3
        if upscale_type == "transpose":
            upscale_kernel_size = 4

        min_axes = [min(kernels) * 2**stage for stage in range(n_stages - 1)]
        for in_features, out_features, min_axis in zip(features[:-1], features[1:], min_axes, strict=True):
            if min_axis >= 32:
                # Limit the number of modes for small images
                axis_modes = min(min_axis // 16, n_modes)
                layers.append(
                    UpscaleBlock3DSpectral(
                        in_features,
                        out_features,
                        num_modes=(axis_modes, axis_modes, axis_modes),
                        upscale_factor=2,
                        batch_norm=self.use_batch_norm,
                        upscale_type=upscale_type,
                        activation_function=build_activation(act_fun),
                        residual=residual,
                    )
                )
            else:
                layers.append(
                    UpscaleBlock3D(
                        in_features,
                        out_features,
                        kernel_size=upscale_kernel_size,
                        upscale_factor=2,
                        batch_norm=self.use_batch_norm,
                        upscale_type=upscale_type,
                        activation_function=build_activation(act_fun),
                        residual=residual,
                    )
                )

        # Build the final layers
        layers.append(
            UpscaleBlock3DSpectral(
                features[-1],
                num_channels,
                num_modes=(n_modes, n_modes, n_modes),
                upscale_factor=2,
                upscale_type=upscale_type,
                bias=last_bias,
                residual=False,
            )
        )

        layers.append(self.last_layer)
        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = torch.reshape(input, (input.shape[0], input.shape[1], 1, 1, 1))
        return self.main(x)


class Generator3DVoxel(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        z_kernel: int = 4,
        y_kernel: int = 4,
        x_kernel: int = 4,
        upscale_type: str = "nearest",
        residual: bool = False,
        act_fun: str = "ReLU",
        last_bias: bool = False,
        x_pixels: Optional[int] = None,
        y_pixels: Optional[int] = None,
        z_pixels: Optional[int] = None,
        **_,
    ) -> None:
        """
        Generator that uses a dense 3D generator to estimate a 3D field.
        """
        super().__init__()
        self.use_batch_norm: bool = use_batch_norm
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer

        kernels = (x_kernel, y_kernel, z_kernel)
        if any(kernel <= 0 for kernel in kernels):
            raise ValueError(f"x_kernel, y_kernel, and z_kernel must be positive, got {kernels}")
        if im_size <= 0:
            raise ValueError(f"im_size must be positive, got {im_size}")

        max_kernel = max(kernels)
        if im_size % max_kernel != 0:
            raise ValueError(
                f"im_size ({im_size}) must be divisible by max(x_kernel, y_kernel, z_kernel) ({max_kernel})"
            )

        scale_factor = im_size // max_kernel
        if scale_factor < 2 or (scale_factor & (scale_factor - 1)) != 0:
            raise ValueError(
                f"im_size ({im_size}) must be max(x_kernel, y_kernel, z_kernel) ({max_kernel}) times "
                "a power of 2 with at least one upscaling stage"
            )

        n_stages = scale_factor.bit_length() - 1
        output_shape = tuple(kernel * scale_factor for kernel in kernels)
        field_x = output_shape[0]
        field_y = output_shape[1]
        field_z = output_shape[2]
        if x_pixels is not None:
            field_x = x_pixels
        if y_pixels is not None:
            field_y = y_pixels
        if z_pixels is not None:
            field_z = z_pixels
        field_shape = (field_x, field_y, field_z)
        if output_shape != field_shape:
            raise ValueError(
                f"x_kernel, y_kernel, z_kernel ({x_kernel}, {y_kernel}, {z_kernel}) give a "
                f"{output_shape[0]} x {output_shape[1]} x {output_shape[2]} output, but the fields are "
                f"{field_shape[0]} x {field_shape[1]} x {field_shape[2]}: the kernels need the fields' aspect ratio"
            )

        features = [int(min(min_features * 2 ** (n_stages - 1 - stage), max_features)) for stage in range(n_stages)]
        out_features = features[0]

        # Build first layers
        layers: list[nn.Module] = [self.first_layer]

        # Note: Swap the normal order of the separable conv for the first layer to add more complexity
        reshape_layers: list[nn.Module] = [
            nn.Conv3d(input_size, out_features, kernel_size=1, stride=1, padding="same", bias=False),
            nn.ConvTranspose3d(
                out_features,
                out_features,
                (x_kernel, y_kernel, z_kernel),
                stride=1,
                padding=0,
                bias=False,
                groups=out_features,
            ),
        ]
        if use_batch_norm:
            reshape_layers.append(nn.BatchNorm3d(out_features))
        reshape_layers.append(build_activation(act_fun))
        layers.append(nn.Sequential(*reshape_layers))

        # Build middle layers
        upscale_kernel_size = 3
        if upscale_type == "transpose":
            upscale_kernel_size = 4

        for in_features, out_features in zip(features[:-1], features[1:], strict=True):
            layers.append(
                UpscaleBlock3D(
                    in_features,
                    out_features,
                    kernel_size=upscale_kernel_size,
                    upscale_factor=2,
                    batch_norm=self.use_batch_norm,
                    upscale_type=upscale_type,
                    activation_function=build_activation(act_fun),
                    residual=residual,
                    separable_conv=True,
                )
            )

        # Build the final layers
        layers.append(
            UpscaleBlock3D(
                features[-1],
                num_channels,
                kernel_size=upscale_kernel_size,
                upscale_factor=2,
                upscale_type=upscale_type,
                residual=False,
                separable_conv=False,
                bias=last_bias,
            )
        )

        layers.append(self.last_layer)
        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = torch.reshape(input, (input.shape[0], input.shape[1], 1, 1, 1))
        return self.main(x)


class GenSubPixelConv(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        y_kernel: int = 4,
        x_kernel: int = 4,
        act_fun: str = "ReLU",
        last_bias: bool = False,
    ) -> None:
        super(GenSubPixelConv, self).__init__()
        self.activation_functions: Dict[str, nn.Module] = {
            "ReLU": nn.ReLU(inplace=True),
            "Tanh": nn.Tanh(),
            "Softplus": nn.Softplus(),
            "SoftSign": nn.Softsign(),
            "Mish": nn.Mish(inplace=True),
            "SiLU": nn.SiLU(inplace=True),
            "GELU": nn.GELU(),
            "CELU": nn.SELU(inplace=True),
            "LeakyReLU": nn.LeakyReLU(inplace=True),
            "ELU": nn.ELU(inplace=True),
        }
        activation_function = self.activation_functions[act_fun]
        self.use_batch_norm: bool = use_batch_norm
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer
        # some possible last layers include
        # nn.Tanh()
        # nn.Identity()
        # nn.ReLU(True)
        # RB()
        n_layers = np.log2(im_size) - 1
        if np.floor(n_layers) != n_layers:
            print("warning: output_size ({im_size}) is not a power of 2")
        n_layers = int(np.floor(n_layers))

        l1_out_features = np.minimum(min_features * 2**n_layers, max_features)
        first_kernel = (y_kernel, x_kernel)
        max_kernel = max(first_kernel)
        if self.use_batch_norm:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose2d(
                    in_channels=input_size,
                    out_channels=l1_out_features,
                    kernel_size=first_kernel,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                # ConvPixelShuffle(
                #     input_size,
                #     l1_out_features,
                #     upscale_factor=2,
                #     kernel_size=first_kernel,
                #     stride=1,
                #     padding=0,
                #     bias=False,
                # ),
                nn.BatchNorm2d(l1_out_features),
                activation_function,
            )
        else:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose2d(
                    in_channels=input_size,
                    out_channels=l1_out_features,
                    kernel_size=first_kernel,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                # ConvPixelShuffle(
                #     input_size,
                #     l1_out_features,
                #     upscale_factor=2,
                #     # kernel_size=first_kernel,
                #     # stride=1,
                #     # padding=0,
                #     bias=False,
                # ),
                activation_function,
            )
        target_image = im_size // 2
        middle_layers = ()
        out_features = min_features
        while target_image > max_kernel:
            target_image = target_image // 2
            if out_features * 2 <= l1_out_features:
                in_features = out_features * 2
            else:
                in_features = out_features
            # print(in_features, out_features)
            if self.use_batch_norm:
                middle_layers = (
                    # nn.ConvTranspose2d(
                    #     in_channels=in_features,
                    #     out_channels=out_features,
                    #     kernel_size=4,
                    #     stide=2,
                    #     padding=1,
                    #     bias=False
                    # ),
                    ConvPixelShuffle(
                        in_features,
                        out_features,
                        upscale_factor=2,
                        # kernel_size=4,
                        # stride=2,
                        # padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_features),
                    activation_function,
                ) + middle_layers
            else:
                middle_layers = (
                    # nn.ConvTranspose2d(
                    #     in_channels=in_features,
                    #     out_channels=out_features,
                    #     kernel_size=4,
                    #     stide=2,
                    #     padding=1,
                    #     bias=False
                    # ),
                    ConvPixelShuffle(
                        in_features,
                        out_features,
                        upscale_factor=2,
                        # kernel_size=4,
                        # stride=2,
                        # padding=1,
                        bias=False,
                    ),
                    activation_function,
                ) + middle_layers
            out_features = in_features

        layers = (
            layer_1
            + middle_layers
            + (
                # nn.ConvTranspose2d(
                #     in_channels=min_features,
                #     out_channels=num_channels,
                #     kernel_size=4,
                #     stide=2,
                #     padding=1,
                #     bias=False
                # ),
                ConvPixelShuffle(
                    min_features,
                    num_channels,
                    upscale_factor=2,
                    # kernel_size=4,
                    # stride=2,
                    # padding=1,
                    bias=last_bias,
                ),
                # Hardtanh and (None) also seem to work well
                self.last_layer,
            )
        )

        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class GenResizeConv(nn.Module):
    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        y_kernel: int = 4,
        x_kernel: int = 4,
        act_fun: str = "ReLU",
    ) -> None:
        super(GenResizeConv, self).__init__()
        self.activation_functions: Dict[str, nn.Module] = {
            "ReLU": nn.ReLU(inplace=True),
            "Tanh": nn.Tanh(),
            "Softplus": nn.Softplus(),
            "SoftSign": nn.Softsign(),
            "Mish": nn.Mish(inplace=True),
            "SiLU": nn.SiLU(inplace=True),
            "GELU": nn.GELU(),
            "CELU": nn.SELU(inplace=True),
            "LeakyReLU": nn.LeakyReLU(inplace=True),
            "ELU": nn.ELU(inplace=True),
        }
        activation_function = self.activation_functions[act_fun]
        self.use_batch_norm: bool = use_batch_norm
        self.first_layer: nn.Module = first_layer
        self.last_layer: nn.Module = last_layer
        # some possible last layers include
        # nn.Tanh()
        # nn.Identity()
        # nn.ReLU(True)
        # RB()
        n_layers = np.log2(im_size) - 1
        if np.floor(n_layers) != n_layers:
            print("warning: output_size ({im_size}) is not a power of 2")
        n_layers = int(np.floor(n_layers))

        l1_out_features = np.minimum(min_features * 2**n_layers, max_features)
        first_kernel = (y_kernel, x_kernel)
        max_kernel = max(first_kernel)
        if self.use_batch_norm:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose2d(
                    in_channels=input_size,
                    out_channels=l1_out_features,
                    kernel_size=first_kernel,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(l1_out_features),
                activation_function,
            )
        else:
            layer_1 = (
                self.first_layer,
                nn.ConvTranspose2d(
                    in_channels=input_size,
                    out_channels=l1_out_features,
                    kernel_size=first_kernel,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                # ConvPixelShuffle(
                #     input_size,
                #     l1_out_features,
                #     upscale_factor=2,
                #     # kernel_size=first_kernel,
                #     # stride=1,
                #     # padding=0,
                #     bias=False,
                # ),
                activation_function,
            )
        target_image = im_size // 2
        middle_layers = ()
        out_features = min_features
        for _ in range(n_layers - 1):
            first_kernel = (first_kernel[0] * 2, first_kernel[1] * 2)
        final_image = first_kernel
        while target_image > max_kernel:
            first_kernel = (first_kernel[0] // 2, first_kernel[1] // 2)
            target_image = target_image // 2
            if out_features * 2 <= l1_out_features:
                in_features = out_features * 2
            else:
                in_features = out_features
            # print(in_features, out_features)
            if self.use_batch_norm:
                middle_layers = (
                    nn.Upsample(first_kernel),
                    nn.Conv2d(
                        in_channels=in_features,
                        out_channels=out_features,
                        kernel_size=(3, 3),
                        padding="same",
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_features),
                    activation_function,
                ) + middle_layers
            else:
                middle_layers = (
                    nn.Upsample(first_kernel),
                    nn.Conv2d(
                        in_channels=in_features,
                        out_channels=out_features,
                        kernel_size=(3, 3),
                        padding="same",
                        bias=False,
                    ),
                    activation_function,
                ) + middle_layers
            out_features = in_features

        layers = (
            layer_1
            + middle_layers
            + (
                nn.Upsample(final_image),
                nn.Conv2d(
                    in_channels=min_features,
                    out_channels=num_channels,
                    kernel_size=(3, 3),
                    padding="same",
                    bias=False,
                ),
                # Hardtanh and (None) also seem to work well
                self.last_layer,
            )
        )

        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class GenResizeResNet(nn.Module):
    """Resize-convolution generator with residual blocks and coordinate channels.

    A (n, input_size, 1, 1) input becomes a (y_kernel, x_kernel) seed through a transposed
    convolution, and each stage doubles it (nearest-neighbour upsampling, then a 3x3
    convolution) until the long side is im_size. Unlike a stride-2 transposed convolution,
    every output pixel sees the same kernel, so there is no checkerboard. Stage widths are
    min(min_features * 2**k, max_features), k counted from the finest stage. In addition:

    * `blocks` residual blocks follow each stage's convolution, including the full-resolution
      stage. A sequence gives the count per stage, coarse to fine, so depth can go to the fine
      stages that resolve thin structure.
    * `coord_channels` appends normalized (y, x) coordinates to every stage input. Otherwise
      position is only known through the seed, and the stages, being translation invariant,
      can leave seams on the edges of the upsampled seed cells.
    * convolutions have a bias when batch norm is off.

    The output is (y_kernel, x_kernel) times a power of 2. When `y_pixels` and `x_pixels` are given
    (prof-trainer passes the fields' size), the output must match both, so kernels with the wrong
    aspect ratio fail here rather than as a shape mismatch in the loss.
    """

    def __init__(
        self,
        input_size: int,
        im_size: int,
        num_channels: int,
        min_features: int = 64,
        max_features: int = 512,
        first_layer: nn.Module = nn.Identity(),
        last_layer: nn.Module = nn.Tanh(),
        use_batch_norm: bool = True,
        y_kernel: int = 4,
        x_kernel: int = 4,
        act_fun: str = "ReLU",
        blocks: Union[int, Sequence[int]] = 1,
        coord_channels: bool = True,
        last_bias: bool = False,
        y_pixels: Optional[int] = None,
        x_pixels: Optional[int] = None,
        **_,
    ) -> None:
        super().__init__()
        max_kernel = max(y_kernel, x_kernel)
        n_stages = int(round(np.log2(im_size / max_kernel)))
        if n_stages < 1 or max_kernel * 2**n_stages != im_size:
            raise ValueError(f"im_size ({im_size}) must be max(y_kernel, x_kernel) ({max_kernel}) times a power of 2")
        output_shape = (y_kernel * 2**n_stages, x_kernel * 2**n_stages)
        field_shape = (y_pixels or output_shape[0], x_pixels or output_shape[1])
        if output_shape != field_shape:
            raise ValueError(
                f"y_kernel, x_kernel ({y_kernel}, {x_kernel}) give a {output_shape[0]} x {output_shape[1]} output,"
                f" but the fields are {field_shape[0]} x {field_shape[1]}: the kernels need the fields' aspect ratio"
            )
        n_blocks = [blocks] * n_stages if isinstance(blocks, int) else list(blocks)
        if len(n_blocks) != n_stages:
            raise ValueError(f"blocks needs one entry per stage ({n_stages}), got {len(n_blocks)}")
        # features after the seed (k = 0) and after each stage, coarse to fine
        features = [int(min(min_features * 2 ** (n_stages - 1 - k), max_features)) for k in range(n_stages)]
        features.append(min_features)
        n_coords = 2 if coord_channels else 0

        def norm_act(f: int) -> list[nn.Module]:
            return ([nn.BatchNorm2d(f)] if use_batch_norm else []) + [build_activation(act_fun)]

        layers: list[nn.Module] = [
            first_layer,
            nn.ConvTranspose2d(input_size, features[0], kernel_size=(y_kernel, x_kernel), bias=False),
        ] + norm_act(features[0])
        for k in range(n_stages):
            layers.append(nn.Upsample((y_kernel * 2 ** (k + 1), x_kernel * 2 ** (k + 1)), mode="nearest"))
            if coord_channels:
                layers.append(AddCoords())
            layers.append(
                nn.Conv2d(
                    features[k] + n_coords, features[k + 1], kernel_size=3, padding="same", bias=not use_batch_norm
                )
            )
            layers += norm_act(features[k + 1])
            layers += [ResBlock(features[k + 1], build_activation(act_fun), use_batch_norm) for _ in range(n_blocks[k])]
        layers += [nn.Conv2d(features[-1], num_channels, kernel_size=3, padding="same", bias=last_bias), last_layer]
        self.main: nn.Sequential = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)


class FlatView(nn.Module):
    def __init__(self, output_shape: int) -> None:
        super(FlatView, self).__init__()
        self.output_shape = output_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(-1, self.output_shape)


class Encoder(nn.Module):
    def __init__(
        self,
        im_size: int,
        num_channels: int,
        latent_size: int,
        n_output: int,
        min_features: int = 64,
        max_features: int = 512,
        y_kernel: int = 4,
        x_kernel: int = 4,
        latent_actfun: nn.Module = nn.ReLU(True),
        last_layer: nn.Module = nn.Identity(),
    ) -> None:
        super(Encoder, self).__init__()
        n_layers = np.log2(im_size) - 1
        if np.floor(n_layers) != n_layers:
            print("warning: im_size ({im_size}) is not a power of 2")
        n_layers = int(np.floor(n_layers))
        first_kernel = (y_kernel, x_kernel)
        # min_kernel = min(first_kernel)
        max_kernel = max(first_kernel)
        if max_kernel < 4:
            first_kernel = (y_kernel, x_kernel)
            n_layers += 1
        layers = ()
        in_features = num_channels
        out_features = min_features
        for i in range(n_layers - 1):
            if i > 0:
                out_features = min(max_features, in_features * 2)
            layers += (
                nn.Conv2d(
                    in_channels=in_features,
                    out_channels=out_features,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=True,
                ),
                nn.BatchNorm2d(out_features),
                nn.ReLU(True),
            )
            in_features = out_features

        layers += (
            nn.Conv2d(
                in_channels=in_features,
                out_channels=latent_size,
                kernel_size=first_kernel,
                stride=1,
                padding=0,
                bias=True,
            ),
            # Sigmoid
            # nn.Tanh(),
            latent_actfun,
            nn.Identity(),
            FlatView(latent_size),
            nn.Linear(latent_size, n_output),
            last_layer,
        )
        # print(layers)
        self.main: nn.Sequential = nn.Sequential(*layers)
        self.layer_count: int = 0
        for _ in self.main.modules():
            self.layer_count += 1

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)

    def latent_space(self, x: torch.Tensor) -> torch.Tensor:
        count = 0
        for m in self.main.modules():
            if count > 0:
                x = m(x)
            count += 1
            if count + 2 == self.layer_count:
                break
        return x

    def params_from_latent(self, x: torch.Tensor) -> torch.Tensor:
        count = 0
        for m in self.main.modules():
            count += 1
            if count + 2 >= self.layer_count:
                x = m(x)
        return x


class ConvAutoencoder(nn.Module):
    def __init__(
        self,
        im_size: int,
        num_channels: int,
        latent_size: int,
        min_features: int = 64,
        max_features: int = 512,
        ngpus: int = 0,
    ) -> None:
        super().__init__()
        self.ngpus = ngpus

        raise Exception("This method is under construction")
        # TODO: These calls don't match their function signature
        """
        self.encoder = Encoder(
            im_size=im_size,
            num_channels=num_channels,
            latent_size=latent_size,
            min_features=min_features,
            max_features=max_features,
            ngpus=ngpus,
        )
        self.decoder = Generator(
            im_size=im_size,
            num_channels=num_channels,
            input_size=latent_size,
            min_features=min_features,
            max_features=max_features,
            ngpus=ngpus,
        )
        """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        raise Exception("This method is under construction")
        x = self.encoder(input)
        return self.decoder(x)


def build_generator(
    generator_type: str,
    input_size: int = 1,
    im_size: int = 1,
    num_channels: int = 1,
    intermediate_channels: int = 3,
    min_features: int = 64,
    max_features: int = 512,
    first_layer: nn.Module = nn.Identity(),
    last_layer: nn.Module = nn.Tanh(),
    use_batch_norm: bool = True,
    y_kernel: int = 4,
    x_kernel: int = 4,
    z_kernel: int = 4,
    act_fun: str = "ReLU",
    upscale_type: str = "transpose",
    residual: bool = False,
    last_bias: bool = False,
    res_blocks: Union[int, Sequence[int]] = 1,
    coord_channels: bool = True,
    y_pixels: Optional[int] = None,
    x_pixels: Optional[int] = None,
    z_pixels: Optional[int] = None,
) -> nn.Module:

    if generator_type == "legacy":
        return Generator(
            input_size,
            im_size,
            num_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            last_layer=last_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=y_kernel,
            x_kernel=x_kernel,
            act_fun=act_fun,
            last_bias=last_bias,
        )

    elif generator_type == "2D":
        return Generator2D(
            input_size,
            im_size,
            num_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            last_layer=last_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=y_kernel,
            x_kernel=x_kernel,
            act_fun=act_fun,
            upscale_type=upscale_type,
            residual=residual,
            last_bias=last_bias,
            y_pixels=y_pixels,
            x_pixels=x_pixels,
        )

    elif generator_type == "2D-resize-resnet":
        return GenResizeResNet(
            input_size,
            im_size,
            num_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            last_layer=last_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=y_kernel,
            x_kernel=x_kernel,
            act_fun=act_fun,
            blocks=res_blocks,
            coord_channels=coord_channels,
            last_bias=last_bias,
            y_pixels=y_pixels,
            x_pixels=x_pixels,
        )

    elif generator_type == "3D-triplane":
        return Generator3DTriplane(
            input_size,
            im_size,
            num_channels,
            intermediate_channels=intermediate_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            last_layer=last_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=y_kernel,
            x_kernel=x_kernel,
            z_kernel=z_kernel,
            act_fun=act_fun,
            upscale_type=upscale_type,
            residual=residual,
            last_bias=last_bias,
            x_pixels=x_pixels,
            y_pixels=y_pixels,
            z_pixels=z_pixels,
        )

    elif generator_type == "3D-spectral":
        raise NotImplementedError("3D spectral generators are under construction")
        # return Generator3DSpectral(
        #     input_size,
        #     im_size,
        #     num_channels,
        #     min_features=min_features,
        #     max_features=max_features,
        #     first_layer=first_layer,
        #     last_layer=last_layer,
        #     use_batch_norm=use_batch_norm,
        #     y_kernel=y_kernel,
        #     x_kernel=x_kernel,
        #     z_kernel=z_kernel,
        #     act_fun=act_fun,
        #     upscale_type=upscale_type,
        #     residual=residual,
        #     last_bias=last_bias,
        # )
    elif generator_type == "3D-voxel":
        return Generator3DVoxel(
            input_size,
            im_size,
            num_channels,
            min_features=min_features,
            max_features=max_features,
            first_layer=first_layer,
            last_layer=last_layer,
            use_batch_norm=use_batch_norm,
            y_kernel=y_kernel,
            x_kernel=x_kernel,
            z_kernel=z_kernel,
            act_fun=act_fun,
            upscale_type=upscale_type,
            residual=residual,
            last_bias=last_bias,
            x_pixels=x_pixels,
            y_pixels=y_pixels,
            z_pixels=z_pixels,
        )
    raise Exception(f"Unrecognized generator type: {generator_type}")
