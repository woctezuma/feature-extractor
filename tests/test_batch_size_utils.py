import argparse

import pytest
import torch

from src.batch_size_utils import (
    DEFAULT_CPU_BATCH_SIZE,
    auto_batch_size,
    resolve_batch_size,
)
from src.parser_utils import parse_batch_size


class DummyModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


def test_parse_batch_size_integer():
    assert parse_batch_size("256") == 256
    assert parse_batch_size("1") == 1


def test_parse_batch_size_auto():
    assert parse_batch_size("auto") == "auto"


@pytest.mark.parametrize("value", ["0", "-3", "1.5", "abc", ""])
def test_parse_batch_size_invalid(value: str):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_batch_size(value)


def test_resolve_batch_size_passthrough():
    model = DummyModel()
    assert resolve_batch_size(128, model, torch.device("cpu")) == 128


def test_resolve_batch_size_invalid():
    model = DummyModel()
    with pytest.raises(ValueError):
        resolve_batch_size("huge", model, torch.device("cpu"))


def test_auto_batch_size_falls_back_on_cpu():
    model = DummyModel()
    batch_size = auto_batch_size(model, torch.device("cpu"), input_shape=(3, 16, 16))
    assert batch_size == DEFAULT_CPU_BATCH_SIZE


def test_resolve_batch_size_auto_on_cpu():
    model = DummyModel()
    batch_size = resolve_batch_size("auto", model, torch.device("cpu"), (3, 16, 16))
    assert isinstance(batch_size, int)
    assert batch_size > 0
