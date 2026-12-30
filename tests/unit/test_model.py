# Copyright 2025, Lawrence Livermore National Security, LLC and professor
# contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from professor.vela.config import Config
from professor.vela.model import PyTorchModel


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(PyTorchModel, "_get_checkpoint_device", lambda self, device_id: torch.device("cpu"))
    return Config(str(Path(__file__).with_name("test-config.yml")))


def test_disabled_compiler(config, monkeypatch):
    compiler = Mock()
    monkeypatch.setattr(torch, "compile", compiler, raising=False)
    config.jit = False
    PyTorchModel(config)
    compiler.assert_not_called()


def test_missing_compiler(config, monkeypatch, caplog):
    monkeypatch.delattr(torch, "compile", raising=False)
    model = PyTorchModel(config).models[0]
    model.inference()
    assert "torch.compile is unavailable" in caplog.text


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="requires torch.compile")
@pytest.mark.parametrize("failure", [RuntimeError("test backend failed"), MemoryError("out of memory")])
def test_lazy_backend_failure(config, monkeypatch, caplog, failure):
    compile_model = torch.compile

    def failing_backend(graph, example_inputs):
        raise failure

    def compile_with_failing_backend(module):
        return compile_model(module, backend=failing_backend)

    monkeypatch.setattr(torch, "compile", compile_with_failing_backend)
    if isinstance(failure, MemoryError):
        with pytest.raises(MemoryError, match="out of memory"):
            PyTorchModel(config)
        return
    model = PyTorchModel(config).models[0]
    assert "Using eager inference" in caplog.text
    assert "test backend failed" in caplog.text
    model.tensor.add_(0.25)
    model.inference()
    with torch.no_grad():
        torch.testing.assert_close(model.image, model.ref(model.tensor).float())


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="requires torch.compile")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_compiled_inference(config, monkeypatch, dtype):
    config.half_precision = dtype == torch.float16
    config.jit = False
    eager = PyTorchModel(config).models[0]

    compile_model = torch.compile
    candidates = []

    def compile_with_eager_backend(module):
        candidate = compile_model(module, backend="eager")
        candidates.append(candidate)
        return candidate

    monkeypatch.setattr(torch, "compile", compile_with_eager_backend)
    config.jit = True
    model = PyTorchModel(config).models[0]
    assert candidates == [model.ref]
    assert model.tensor.dtype == dtype
    with torch.no_grad():
        for offset in (0, 0.25):
            eager.tensor.add_(offset)
            model.tensor.add_(offset)
            torch.testing.assert_close(model.ref(model.tensor), eager.ref(eager.tensor))
            model.inference()
            eager.inference()
            torch.testing.assert_close(model.image, eager.image)


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="requires torch.compile")
def test_forward_error_propagates(config, monkeypatch):
    candidate = Mock(side_effect=ValueError("invalid model input"))
    monkeypatch.setattr(torch, "compile", Mock(return_value=candidate))
    with pytest.raises(ValueError, match="invalid model input"):
        PyTorchModel(config)
