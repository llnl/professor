# Copyright 2026, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from neuralop.layers.spectral_convolution import SpectralConv
from torch.nn.parallel import DistributedDataParallel

from professor import mltrainer
from professor.torch_models import build_generator
from professor.utils import LRScheduleSettings


def _tiny_model():
    # At 8 x 8 only the final upscaler is spectral. Nearest upsamples before the 8-mode convolution.
    model = build_generator(
        "2D-spectral", im_size=8, min_features=2, max_features=2, upscale_type="nearest", use_batch_norm=False
    )
    assert any(isinstance(layer, SpectralConv) for layer in model.modules())
    return model


def _batch():
    inputs = torch.tensor([0.5, 1.5]).view(2, 1, 1, 1)
    target = torch.linspace(-1, 1, 128).reshape(2, 1, 8, 8)
    return inputs, target


def _update(model, optimizers, schedulers, inputs, target):
    model.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(model(inputs), target).backward()
    mltrainer._step_optimizers(optimizers, schedulers)


@pytest.fixture
def training_device(plain_adam, tmp_path):
    if plain_adam == "1":
        yield torch.device("cpu")
        return
    if not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("complex ZeRO broadcasts require a GPU with NCCL/RCCL")
    dist.init_process_group("nccl", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        yield torch.device("cuda", torch.cuda.current_device())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("plain_adam", "optimizer_names"),
    [("0", {"optimizer", "optimizer_complex"}), ("1", {"optimizer"})],
    ids=["split-zero", "plain-adam"],
)
def test_spectral_checkpoint_resumes_next_update(training_device, tmp_path, monkeypatch, plain_adam, optimizer_names):
    monkeypatch.setenv("PROF_PLAIN_ADAM", plain_adam)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = _tiny_model().to(training_device)
    inputs, target = (tensor.to(training_device) for tensor in _batch())
    settings = LRScheduleSettings(total_steps=3, lr_schedule="cosine")
    lr = 0.01
    optimizers = mltrainer._build_optimizers(model, lr)
    assert optimizers.keys() == optimizer_names
    schedulers = mltrainer._build_schedulers(optimizers, settings, {}, restart_step=0)
    initial = deepcopy(model.state_dict())
    _update(model, optimizers, schedulers, inputs, target)

    changed = {p.is_complex() for name, p in model.named_parameters() if not torch.equal(initial[name], p)}
    assert changed == {False, True}
    path = str(tmp_path / "0000.pt")
    mltrainer._save_checkpoint(path, model, optimizers, schedulers, settings, rank=0)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["scheduler"]["last_epoch"] == 1
    for name in optimizer_names:
        saved = checkpoint[name]
        assert saved["state"]
        assert saved["param_groups"][0]["lr"] == pytest.approx(lr * settings.factor(1))

    resumed = _tiny_model().to(training_device)
    resumed.load_state_dict(checkpoint["model"])
    restored = mltrainer._build_optimizers(resumed, lr)
    saved_settings = LRScheduleSettings.from_checkpoint(checkpoint["lr_schedule"])
    resumed_schedulers = mltrainer._build_schedulers(restored, saved_settings, checkpoint, restart_step=1)

    # A different second target makes the next Adam update depend on the restored moments.
    for current, opts, schedules in [(model, optimizers, schedulers), (resumed, restored, resumed_schedulers)]:
        _update(current, opts, schedules, inputs, -target)
        for scheduler in schedules:
            assert scheduler.last_epoch == 2
            assert scheduler.get_last_lr() == pytest.approx([lr * settings.factor(2)])
    torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=1e-6, atol=1e-7)


def _check_rocm_update(rank, store):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(17 + rank)
        model = _tiny_model().cuda(rank)
        complex_parameters = mltrainer._prepare_complex_ddp(model)
        ddp = DistributedDataParallel(model, device_ids=[rank])
        reference = deepcopy(ddp.module)
        inputs, target = (tensor.cuda(rank) for tensor in _batch())
        optimizers = mltrainer._build_optimizers(ddp, lr=0.01)
        reference_adam = torch.optim.Adam(reference.parameters(), lr=0.01)

        torch.nn.functional.mse_loss(ddp(inputs[rank : rank + 1]), target[rank : rank + 1]).backward()
        mltrainer._average_complex_gradients(complex_parameters)
        torch.nn.functional.mse_loss(reference(inputs), target).backward()
        for opt in optimizers.values():
            opt.step()
        reference_adam.step()

        for actual, expected in zip(ddp.parameters(), reference.parameters(), strict=True):
            if actual.is_complex():
                # Adam's first update alone can hide a constant error in gradient magnitude.
                torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-4, atol=1e-6)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.version.hip or torch.cuda.device_count() < 2, reason="requires two ROCm GPUs")
def test_two_rank_spectral_update_matches_full_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("PROF_PLAIN_ADAM", "0")
    torch.multiprocessing.spawn(_check_rocm_update, args=((tmp_path / "store").as_uri(),), nprocs=2)
