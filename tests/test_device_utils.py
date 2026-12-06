import torch

from src.device_utils import get_device


def test_get_device_default():
    device = get_device()
    assert isinstance(device, torch.device)


def test_get_device_explicit_cpu():
    device = get_device("cpu")
    assert device == torch.device("cpu")


def test_get_device_explicit_string():
    device = get_device("cpu")
    assert device.type == "cpu"
