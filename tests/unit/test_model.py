# Copyright 2025, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import torch

from professor.layers import AlphaLinear
from professor.torch_models import Generator2DWithFNOTuning
from professor.vela.config import Config, build_template_config
from professor.vela.model import PyTorchModel


@pytest.fixture
def hybrid_checkpoint(tmp_path):
    path = tmp_path / "hybrid.pt"
    config_path = tmp_path / "hybrid.yaml"
    build_template_config(
        config_fname=str(config_path),
        checkpoint_path=str(path),
        generator_type="2D-fno-tuning",
        n_inputs=4,
        input_parameters=[(f"parameter_{i}", float(i), float(i + 1)) for i in range(4)],
        x_pixels=8,
        y_pixels=8,
        min_features=2,
        max_features=2,
        fno_nmodes=2,
        upscale_type="nearest",
    )
    reference = Generator2DWithFNOTuning(4, 8, 1, 2, 2, fno_nmodes=2, last_layer=AlphaLinear()).eval()
    reference.main[1][1].running_mean.fill_(0.75)
    return Config(str(config_path)), path, reference


@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "module-prefix"])
def test_vela_loads_hybrid_checkpoint(hybrid_checkpoint, wrapped, monkeypatch):
    config, path, reference = hybrid_checkpoint
    assert not config.half_precision
    source = reference
    if wrapped:
        source = torch.nn.DataParallel(reference)
        config.half_precision = True  # Older generated configs.
    torch.save({"model": source.state_dict()}, path)

    forwards = []
    forward = Generator2DWithFNOTuning.forward

    def record_forward(model, inputs):
        forwards.append((model.training, inputs.detach().clone()))
        return forward(model, inputs)

    monkeypatch.setattr(Generator2DWithFNOTuning, "forward", record_forward)
    loaded = PyTorchModel(config).models[0]
    training, first_input = forwards[0]
    assert not training
    assert first_input.device == loaded.device
    torch.testing.assert_close(first_input.flatten().cpu(), torch.tensor([0.5, 1.5, 2.5, 3.5]))
    reference.to(loaded.device)
    with torch.no_grad():
        torch.testing.assert_close(loaded.image, reference(loaded.tensor).cpu())
    torch.testing.assert_close(dict(loaded.ref.named_parameters()), dict(reference.named_parameters()))
    torch.testing.assert_close(dict(loaded.ref.named_buffers()), dict(reference.named_buffers()))


def test_vela_strictly_checks_hybrid_state(hybrid_checkpoint):
    config, path, reference = hybrid_checkpoint
    state = reference.state_dict()
    del state["main.1.1.running_mean"]
    state["unexpected_weight"] = torch.ones(1)
    torch.save({"model": state}, path)
    with pytest.raises(RuntimeError, match="(?s)Missing key.*running_mean.*Unexpected key.*unexpected_weight"):
        PyTorchModel(config)
