from pathlib import Path

import torch
from PIL import Image

from src.dataloader_utils import collate_fn, get_dataloader
from src.transform_utils import get_transform


def _make_image(path: Path, size=(40, 60)):
    img = Image.new("RGB", size, color=(10, 20, 30))
    img.save(path)


def test_collate_fn_stacks_tensors():
    batch = [torch.zeros(3, 8, 8), torch.ones(3, 8, 8)]
    out = collate_fn(batch)
    assert out.shape == (2, 3, 8, 8)


def test_get_dataloader_batches(tmp_path: Path):
    for i in range(5):
        _make_image(tmp_path / f"img_{i}.jpg")
    transform = get_transform(resize_size=32, keep_ratio=False, crop_size=16)
    loader = get_dataloader(str(tmp_path), transform, batch_size=2, num_workers=0)
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0].shape == (2, 3, 16, 16)
    assert batches[-1].shape == (1, 3, 16, 16)
