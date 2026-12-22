# Copyright 2025, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor


class _ComplexWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.pairs = nn.ParameterList()

    def forward(self) -> tuple[torch.Tensor, ...]:
        return tuple(torch.view_as_complex(pair) for pair in self.pairs)


class GeneratorWeights(nn.Module):
    """Keep native generator names and Adam ordering while sharding complex weights as real pairs."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.param_names = [name for name, _ in model.named_parameters()]
        self.complex_groups = nn.ModuleDict()
        self.complex_locations: dict[str, tuple[str, int]] = {}
        shared = {}
        for name, param in list(model.named_parameters(remove_duplicate=False)):
            if not param.is_complex():
                continue
            if param not in shared:
                # FSDP2 requires a uniform dtype per reduction group. Adam on real pairs
                # uses the same component-wise moments as PyTorch Adam on a complex tensor.
                key = str(param.real.dtype).removeprefix("torch.")
                if key not in self.complex_groups:
                    self.complex_groups[key] = _ComplexWeights()
                group = self.complex_groups[key].pairs
                shared[param] = (key, len(group))
                group.append(nn.Parameter(torch.view_as_real(param.detach()).contiguous(), param.requires_grad))
            self.complex_locations[name] = shared[param]
            parent, _, attr = name.rpartition(".")
            model.get_submodule(parent).register_parameter(attr, None)

    def native_parameter(self, name: str) -> nn.Parameter:
        if name in self.complex_locations:
            key, index = self.complex_locations[name]
            return self.complex_groups[key].pairs[index]
        return self.model.get_parameter(name)

    def adam_parameters(self):
        return (self.native_parameter(name) for name in self.param_names)

    def forward(self, *args, **kwargs):
        if not self.complex_locations:
            return self.model(*args, **kwargs)
        groups = {key: group() for key, group in self.complex_groups.items()}
        weights = {name: groups[key][index] for name, (key, index) in self.complex_locations.items()}
        # SpectralConv indexes its tensor container directly. Supply the gathered views
        # for the duration of the forward, including every alias of a tied weight.
        return torch.func.functional_call(self.model, weights, args, kwargs, tie_weights=False)

    def distribute(self, mesh: DeviceMesh | None, *, sobolev: bool = False) -> nn.Module:
        if mesh is None:
            self.to(torch.device("cuda"))
            return nn.parallel.DistributedDataParallel(self, device_ids=[torch.cuda.current_device()])

        for group in self.complex_groups.values():
            # The generator consumes these views after the group forward returns.
            fully_shard(group, mesh=mesh, reshard_after_forward=False)
        # A nested FSDP backward hook on a differentiable activation does not implement forward AD.
        # The Sobolev JVP enters the root with data that do not require reverse-mode gradients.
        if not sobolev:
            stages = getattr(self.model, "main", self.model)
            for stage in stages.children():
                if next(stage.parameters(), None) is not None:
                    fully_shard(stage, mesh=mesh)
        fully_shard(self, mesh=mesh)
        return self


def _full_cpu(value, complex_pair: bool, rank: int):
    if isinstance(value, DTensor):
        value = value.full_tensor()
    if rank != 0:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if complex_pair and value.ndim:
            value = torch.view_as_complex(value)
    return value


def checkpoint_states(weights: GeneratorWeights, optimizer: torch.optim.Adam):
    """Collect full native tensors on rank zero, keeping Adam's original positional parameter IDs."""
    rank = torch.distributed.get_rank()
    model_state = {}
    state = weights.model.state_dict()
    for name in weights.complex_locations:
        state[name] = weights.native_parameter(name)
    for name, value in state.items():
        full = _full_cpu(value, name in weights.complex_locations, rank)
        if rank == 0:
            model_state[name] = full

    optim_state = optimizer.state_dict()
    optim_state["state"] = {index: dict(slots) for index, slots in optim_state["state"].items()}
    for index, name in zip(optim_state["param_groups"][0]["params"], weights.param_names, strict=True):
        for key, value in optim_state["state"].get(index, {}).items():
            full = _full_cpu(value, name in weights.complex_locations and key != "step", rank)
            if rank == 0:
                optim_state["state"][index][key] = full
    return model_state, optim_state


def load_adam_state(optimizer: torch.optim.Adam, full_state: dict):
    """Shard full Adam moments like their parameter. Step counters stay replicated."""
    for group, saved in zip(optimizer.param_groups, full_state["param_groups"], strict=True):
        for param, index in zip(group["params"], saved["params"], strict=True):
            for key, value in full_state["state"].get(index, {}).items():
                if key == "step" or not isinstance(value, torch.Tensor):
                    continue
                if value.is_complex():
                    value = torch.view_as_real(value)
                if isinstance(param, DTensor):
                    # Every rank reads the same CPU checkpoint.
                    value = distribute_tensor(value, param.device_mesh, param.placements, src_data_rank=None)
                full_state["state"][index][key] = value
    optimizer.load_state_dict(full_state)
