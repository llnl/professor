# Copyright 2025, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import copy

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from professor._trainer_fsdp import GeneratorWeights, checkpoint_states, load_adam_state
from professor.torch_models import build_generator


class MixedWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(nn.Linear(3, 3))
        self.weight = nn.Parameter(torch.tensor([1 + 2j, 2 - 1j, 3 + 4j], dtype=torch.complex128))

    def forward(self, x):
        return (self.main(x) * self.weight).abs()


def test_spectral_weights_match_native_adam():
    pytest.importorskip("neuralop")
    reference = build_generator("3D-spectral", input_size=2, im_size=8, min_features=2, max_features=4)
    weights = GeneratorWeights(copy.deepcopy(reference))
    adam = torch.optim.Adam(weights.adam_parameters())
    eager_adam = torch.optim.Adam(reference.parameters())
    batch = torch.randn(2, 2, 1, 1)

    for model, optimizer in ((reference, eager_adam), (weights, adam)):
        model(batch).square().mean().backward()
        optimizer.step()

    assert weights.complex_locations
    for name, expected in reference.named_parameters():
        actual = weights.native_parameter(name)
        if expected.is_complex():
            actual = torch.view_as_complex(actual)
        torch.testing.assert_close(actual, expected)


def _step(model, optimizer, batches, rank=None):
    for index, batch in enumerate(batches):
        if rank is not None:
            model.set_requires_gradient_sync(index == len(batches) - 1)
            batch = batch[rank : rank + 1]
        (model(batch).square().mean() / len(batches)).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()


def _check_training(rank, mesh, checkpoint):
    reference = MixedWeights().to(mesh.device_type)
    with torch.no_grad():
        reference.main[0].weight.copy_(torch.eye(3))
        reference.main[0].bias.fill_(0.5)
    generator = copy.deepcopy(reference)
    eager_adam = torch.optim.Adam(reference.parameters())
    layout = GeneratorWeights(generator)
    model = layout.distribute(mesh)
    adam = torch.optim.Adam(layout.adam_parameters())
    assert all(isinstance(p, DTensor) for p in model.parameters())

    batches = torch.arange(12, device=mesh.device_type).float().reshape(2, 2, 3) / 10
    _step(model, adam, batches, rank)
    _step(reference, eager_adam, batches)
    weights, moments = checkpoint_states(layout, adam)
    if rank == 0:
        torch.testing.assert_close(weights, {k: v.cpu() for k, v in reference.state_dict().items()})
        assert weights["weight"].is_complex()
        torch.save((weights, moments), checkpoint)
    dist.barrier()

    weights, moments = torch.load(checkpoint, map_location="cpu")
    resumed = MixedWeights()
    resumed.load_state_dict(weights)
    layout = GeneratorWeights(resumed)
    model = layout.distribute(mesh)
    adam = torch.optim.Adam(layout.adam_parameters())
    load_adam_state(adam, moments)
    _step(model, adam, batches, rank)
    _step(reference, eager_adam, batches)
    weights, _ = checkpoint_states(layout, adam)
    if rank == 0:
        torch.testing.assert_close(weights, {k: v.cpu() for k, v in reference.state_dict().items()})


def _worker(rank, rendezvous, checkpoint):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        _check_training(rank, init_device_mesh("cuda", (2,)), checkpoint)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA or ROCm devices")
def test_mixed_weights_two_ranks(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), tmp_path / "checkpoint.pt"), nprocs=2)
