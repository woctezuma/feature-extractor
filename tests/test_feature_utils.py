from pathlib import Path

import torch
from PIL import Image

from src.dataloader_utils import get_dataloader
from src.feature_utils import extract_features
from src.transform_utils import get_transform


class DummyModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


def _make_image(path: Path, size=(40, 60)):
    img = Image.new("RGB", size, color=(10, 20, 30))
    img.save(path)


def test_extract_features_returns_tensor_and_names(tmp_path: Path):
    for i in range(3):
        _make_image(tmp_path / f"img_{i}.jpg")
    transform = get_transform(resize_size=32, keep_ratio=False, crop_size=16)
    loader = get_dataloader(str(tmp_path), transform, batch_size=2, num_workers=0)
    model = DummyModel()
    features, fnames = extract_features(
        model, loader, batch_size=2, verbose=False, device_arg="cpu"
    )
    assert features.shape == (3, 3)
    assert len(fnames) == 3
    assert all(f.endswith(".jpg") for f in fnames)
