# Copyright 2025, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse

import professor

GENERATOR_ACTIVATION_FUNCTIONS = (
    "ReLU",
    "Tanh",
    "Softplus",
    "SoftSign",
    "Mish",
    "SiLU",
    "GELU",
    "CELU",
    "LeakyReLU",
    "ELU",
)

GENERATOR_TYPES = (
    "legacy",
    "2D",
    "2D-spectral",
    "2D-fno-tuning",
    "2D-resize-resnet",
    "3D-triplane",
    "3D-voxel",
    "3D-spectral",
)


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="prof-trainer",
        description=f"Train full-field machine learning models in regression!\n{professor._name}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    basic_group = parser.add_argument_group(title="Basic Options")
    basic_group.add_argument(
        "--batch_size",
        default=64,
        type=int,
        help="Mini-batch size on each GPU",
    )
    basic_group.add_argument(
        "--lr",
        default=1e-3,
        type=float,
        help="Learning rate used by the optimizer. Note effective learning"
        " rate is applied based on the total number of GPUs and batch size.",
    )
    basic_group.add_argument("--num_epochs", default=100, type=int, help="The total number of training epochs.")
    basic_group.add_argument(
        "--n_checkpoint",
        default=25,
        type=int,
        help="The frequency to checkpoint the model weights to disk.",
    )
    basic_group.add_argument(
        "--run_directory",
        type=str,
        default="",
        help="Directory to save checkpoints and tensorboard results. Will"
        " automatically check this folder if existing checkpoints exist,"
        " and if so restart from the latest checkpoint.",
    )
    basic_group.add_argument("--vis-config", type=str, default="", help="Build a template visualization config file.")
    basic_group.add_argument(
        "--restart_model",
        default="",
        type=str,
        help="The absolute file path to a previous model checkpoint '.pt' file.",
    )

    # Model architecture options
    ma_group = parser.add_argument_group(title="Model Architecture Options")
    ma_group.add_argument(
        "--generator-type",
        type=str,
        default="legacy",
        choices=GENERATOR_TYPES,
        help="Generator type",
    )
    ma_group.add_argument(
        "--min_feature",
        default=32,
        type=int,
        help="Minimum number of channels in the intermediate state of the model.",
    )
    ma_group.add_argument(
        "--x_kernel",
        type=int,
        default=1,
        help="Number of x pixels in the first representation of the model.",
    )
    ma_group.add_argument(
        "--y_kernel",
        type=int,
        default=3,
        help="Number of y pixels in the first representation of the model.",
    )
    ma_group.add_argument(
        "--z_kernel",
        type=int,
        default=1,
        help="Number of z pixels in the first representation of the model.",
    )
    ma_group.add_argument(
        "--upscale-type",
        type=str,
        default="transpose",
        help="Data upscaling method (transpose, nearest, linear)",
    )
    ma_group.add_argument(
        "--no-batch-norm",
        action="store_true",
        help="Build the generator without batch normalization.",
    )
    ma_group.add_argument("--residual", action="store_true", help="Use residual layers in the model.")

    # Advanced model specific architecture options
    model_specific_group = parser.add_argument_group(title="Model Specific Architecture Options")
    model_specific_group.add_argument(
        "--res-blocks",
        type=str,
        default="1",
        help="2D-resize-resnet generator: residual blocks per stage, one count for all stages or a comma"
        " separated count per stage, coarse to fine.",
    )
    model_specific_group.add_argument(
        "--no-coord-channels",
        action="store_true",
        help="2D-resize-resnet generator: do not append (y, x) coordinate channels to the stage inputs.",
    )
    model_specific_group.add_argument(
        "--intermediate-channels",
        type=int,
        default=3,
        help="Number of intermediate channels to use prior to 3D triplane reconstruction",
    )
    model_specific_group.add_argument(
        "--fno-scale",
        type=float,
        default=0.1,
        help="2D-fno-tuning generator: scale applied to the FNO feature correction.",
    )
    model_specific_group.add_argument(
        "--fno-nmodes",
        type=int,
        default=8,
        help="2D-fno-tuning generator: number of Fourier modes per spatial dimension.",
    )
    model_specific_group.add_argument(
        "--act-fun",
        type=str,
        default="ReLU",
        choices=GENERATOR_ACTIVATION_FUNCTIONS,
        help="Activation function to use in the generator.",
    )

    # Dataset options
    dataset_group = parser.add_argument_group(title="Dataset Options")
    dataset_group.add_argument(
        "--dataloader_workers",
        type=int,
        default=6,
        help="The number of threads to use on each rank to stream the data from disk to RAM.",
    )
    dataset_group.add_argument(
        "--dataset_path",
        type=str,
        help="The absolute path to the dataset.",
    )
    dataset_group.add_argument(
        "--dataset_type",
        type=int,
        default=0,
        help="Type 0, 1, or 2 dataset.",
    )
    dataset_group.add_argument(
        "--dataset_file",
        type=str,
        default="filelist.txt",
        help="The plaintext filelist of all of the hdf5 files. This should be located in the `datset_path`.",
    )
    dataset_group.add_argument(
        "--keys",
        default="density,velocity_x,velocity_y,pressure,energy,materials",
        type=str,
        help="Comma separated list of fields to fit model to. "
        "The number of entries must mach the number of fields in your dataset. "
        "The names here are only used to write out tensorboard training logs.",
    )

    scaling_group = parser.add_argument_group(title="Scaling Options")
    scaling_group.add_argument(
        "--field_scaling",
        default="none",
        choices=("none", "std"),
        help="Scale each field to order 1 inside the model. 'std' subtracts the mean and divides by the"
        " standard deviation of each field in the training data. The model output and the logged errors"
        " stay in the units of the dataset; the training loss is on the scaled fields. Default is 'none'.",
    )
    scaling_group.add_argument(
        "--field_offset",
        default="",
        type=str,
        help="Comma separated per-field offsets for the field scaling, (field - offset) / scale."
        " Turns on field scaling and replaces the computed means. Use --field_offset=-1,... when the"
        " first value is negative.",
    )
    scaling_group.add_argument(
        "--field_scale",
        default="",
        type=str,
        help="Comma separated per-field scales for the field scaling. Turns on field scaling and"
        " replaces the computed standard deviations.",
    )
    scaling_group.add_argument(
        "--input_scaling",
        default="none",
        choices=("none", "minmax"),
        help="Scale each input to order 1 inside the model. 'minmax' maps the range of each input in"
        " the training data (after --log_inputs) to [-1, 1]. Default is 'none'.",
    )
    scaling_group.add_argument(
        "--input_offset",
        default="",
        type=str,
        help="Comma separated per-input offsets for the input scaling, (input - offset) / scale."
        " Turns on input scaling and replaces the computed centers. Use --input_offset=-1,... when the"
        " first value is negative.",
    )
    scaling_group.add_argument(
        "--input_scale",
        default="",
        type=str,
        help="Comma separated per-input scales for the input scaling. Turns on input scaling and"
        " replaces the computed half ranges.",
    )
    scaling_group.add_argument(
        "--log_inputs",
        default="",
        type=str,
        help="Comma separated indices of (positive) inputs to take the log of before the input scaling.",
    )
    scaling_group.add_argument(
        "--divide_input_scale",
        default="1,1,1,1",
        type=str,
        help="Comma separated list to divide each input by. Only used on type 2 dataset",
    )
    scaling_group.add_argument(
        "--scaling_samples",
        default=1024,
        type=int,
        help="Number of training samples to estimate the field and input scaling from. Default is 1024.",
    )

    # Learning rate inputs
    lr_group = parser.add_argument_group(title="Learning Rate Scaling and Schedule Options")
    lr_group.add_argument(
        "--lr_scaling",
        dest="lr_scaling",
        action="store_true",
        help="Multiply --lr by batch_multiplier * number of GPUs * batch_size. This is the default.",
    )
    lr_group.add_argument(
        "--no_lr_scaling",
        dest="lr_scaling",
        action="store_false",
        help="Use --lr as the learning rate, without scaling it.",
    )
    lr_group.set_defaults(lr_scaling=True)
    lr_group.add_argument(
        "--lr_schedule",
        default=None,
        choices=("constant", "cosine"),
        help="Learning rate schedule over the optimizer steps of the run, after the warm-up:"
        " 'constant', or 'cosine' decay to lr_min * lr at the last step. Default is 'constant',"
        " or the schedule of the restart checkpoint.",
    )
    lr_group.add_argument(
        "--warmup_steps",
        default=None,
        type=int,
        help="Number of optimizer steps of linear learning rate warm-up from 0. Default is 0,"
        " or the warm-up of the restart checkpoint.",
    )
    lr_group.add_argument(
        "--lr_min",
        default=None,
        type=float,
        help="Final learning rate of the cosine schedule, as a fraction of the learning rate. Default is 0.01,"
        " or the lr_min of the restart checkpoint.",
    )
    lr_group.add_argument(
        "--clip_grad",
        default=0.0,
        type=float,
        help="Clip the global gradient norm to this value before each optimizer step. Default is 0, no clipping.",
    )

    # Loss inputs
    loss_group = parser.add_argument_group(title="Loss Options")
    loss_group.add_argument(
        "--loss_target",
        default="l1",
        type=str,
        help="Pointwise term of the loss: 'l1' for mean absolute error, or 'l2' for mean squared error. Default is l1",
    )
    loss_group.add_argument(
        "--grad_weight",
        default=0.0,
        type=float,
        help="Weight of the loss term on differences of the error between neighbouring pixels. Default 0: off.",
    )
    loss_group.add_argument(
        "--pyr_weight",
        default=0.0,
        type=float,
        help="Weight of the loss term on the Laplacian pyramid of the error. Default 0: off.",
    )
    loss_group.add_argument(
        "--pyr_levels",
        default=5,
        type=int,
        help="Number of band-pass levels of the Laplacian pyramid loss term.",
    )
    loss_group.add_argument(
        "--sobolev_weight",
        default=0.0,
        type=float,
        help="Weight of the loss term matching the model's derivatives with respect to its inputs to"
        " sensitivities stored in the dataset (key --sobolev_key). Default 0: off.",
    )
    loss_group.add_argument(
        "--sobolev_key",
        default="jacobian",
        type=str,
        help="hdf5 key of the field sensitivities d fields / d inputs, one per sample of shape"
        " (k, channels, y, x) for the first k inputs. Only read if --sobolev_weight > 0.",
    )
    loss_group.add_argument(
        "--max_feature",
        default=512,
        type=int,
        help="Maximum number of channels in the intermediate state of the model.",
    )

    # Training performance options
    performance_group = parser.add_argument_group(title="Profiling and Performance Options")
    performance_group.add_argument(
        "--n_sims",
        type=int,
        default=1000000000,
        help="Number of image arrays in your dataset. Use a huge number to "
        " use all data. Use a smaller for quick epoch debugging.",
    )
    performance_group.add_argument(
        "--batch_multiplier",
        default=1,
        type=int,
        help="Number of mini-batches to accumulate before updating model weights.",
    )
    performance_group.add_argument(
        "--seed",
        default=1231,
        type=int,
        help="Does not do much, as two exact training script will return different ML Models.",
    )
    performance_group.add_argument("--profile", action="store_true", help="Enable profiling mode.")
    performance_group.add_argument(
        "--profile_memory", action="store_true", help="Requires --profile to be set, then enable memory profiling mode."
    )
    performance_group.add_argument(
        "--compile", action="store_true", help="Whether to use torch.compile to optimize the module."
    )

    return parser


def prof_trainer() -> None:
    parser = build_parser()
    args = parser.parse_args()

    from professor.mltrainer import main

    main(args)


if __name__ == "__main__":
    prof_trainer()
