from pathlib import Path

import pytest
import torch
from PIL import Image

from src.dataloader_utils import get_dataloader
from src.feature_utils import extract_features, load_checkpoint
from src.transform_utils import get_transform


class DummyModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


class FailAfterOneBatchModel(DummyModel):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("Simulated interruption")
        return super().forward(x)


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


def _make_loader(tmp_path: Path, n_images: int = 5, batch_size: int = 2):
    for i in range(n_images):
        _make_image(tmp_path / f"img_{i}.jpg")
    transform = get_transform(resize_size=32, keep_ratio=False, crop_size=16)
    return get_dataloader(str(tmp_path), transform, batch_size=batch_size, num_workers=0)


def test_checkpoint_saved_after_each_batch(tmp_path: Path):
    loader = _make_loader(tmp_path)
    checkpoint_path = tmp_path / "checkpoint.pth"
    extract_features(
        DummyModel(),
        loader,
        batch_size=2,
        verbose=False,
        device_arg="cpu",
        checkpoint_path=checkpoint_path,
    )
    features, fnames, batches_done = load_checkpoint(checkpoint_path)
    assert batches_done == 3
    assert len(fnames) == 5
    assert torch.concat(features, dim=0).shape == (5, 3)


def test_resume_matches_uninterrupted_extraction(tmp_path: Path):
    loader = _make_loader(tmp_path)
    checkpoint_path = tmp_path / "checkpoint.pth"

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        extract_features(
            FailAfterOneBatchModel(),
            loader,
            batch_size=2,
            verbose=False,
            device_arg="cpu",
            checkpoint_path=checkpoint_path,
        )

    _, _, batches_done = load_checkpoint(checkpoint_path)
    assert batches_done == 1

    features, fnames = extract_features(
        DummyModel(),
        loader,
        batch_size=2,
        verbose=False,
        device_arg="cpu",
        checkpoint_path=checkpoint_path,
        resume=True,
    )

    expected_features, expected_fnames = extract_features(
        DummyModel(),
        loader,
        batch_size=2,
        verbose=False,
        device_arg="cpu",
    )

    assert torch.equal(features, expected_features)
    assert fnames == expected_fnames


def test_resume_ignores_missing_checkpoint(tmp_path: Path):
    loader = _make_loader(tmp_path, n_images=3)
    features, fnames = extract_features(
        DummyModel(),
        loader,
        batch_size=2,
        verbose=False,
        device_arg="cpu",
        checkpoint_path=tmp_path / "missing.pth",
        resume=True,
    )
    assert features.shape == (3, 3)
    assert len(fnames) == 3
