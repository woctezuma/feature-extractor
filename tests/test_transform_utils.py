import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.transform_utils import get_target_image_size, get_transform


def test_get_target_image_size_keep_ratio():
    assert get_target_image_size(256, keep_ratio=True) == 256


def test_get_target_image_size_no_ratio():
    assert get_target_image_size(256, keep_ratio=False) == (256, 256)


def test_get_transform_returns_compose():
    t = get_transform(resize_size=256, keep_ratio=True, crop_size=224)
    assert isinstance(t, transforms.Compose)


def test_get_transform_output_shape():
    t = get_transform(resize_size=256, keep_ratio=False, crop_size=224)
    dummy = Image.fromarray(np.zeros((300, 500, 3), dtype=np.uint8))
    out = t(dummy)
    assert out.shape == (3, 224, 224)
