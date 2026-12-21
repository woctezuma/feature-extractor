import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from extract_fts import CHECKPOINT_FILENAME, main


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


def _make_images(data_dir: Path, n_images: int = 5) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_images):
        img = Image.new("RGB", (40, 60), color=(10 * i, 20, 30))
        img.save(data_dir / f"img_{i}.jpg")


def _run_main(monkeypatch, model: torch.nn.Module, *args: str) -> None:
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: model)
    monkeypatch.setattr(sys, "argv", ["extract_fts.py", *args])
    main()


def _base_args(data_dir: Path, output_dir: Path) -> list[str]:
    return [
        "--data_dir", str(data_dir),
        "--output_dir", str(output_dir),
        "--device", "cpu",
        "--resize_size", "32",
        "--crop_size", "16",
        "--batch_size", "2",
    ]


def test_main_end_to_end(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "images"
    output_dir = tmp_path / "features"
    _make_images(data_dir)

    _run_main(monkeypatch, DummyModel(), *_base_args(data_dir, output_dir))

    features = torch.load(output_dir / "fts.pth", weights_only=True)
    assert features.shape == (5, 3)

    npy = np.load(output_dir / "fts.npy", allow_pickle=False)
    assert npy.shape == (5, 3)
    assert npy.dtype == np.float16

    with (output_dir / "img_list.json").open() as f:
        fnames = json.load(f)
    assert len(fnames) == 5
    assert all(f.endswith(".jpg") for f in fnames)

    with np.load(output_dir / "fts.npz", allow_pickle=False) as npz:
        assert npz["features"].shape == (5, 3)
        assert npz["image_paths"].tolist() == fnames
        metadata = json.loads(str(npz["metadata"]))
        assert metadata["crop_size"] == 16
        assert metadata["batch_size"] == 2


def test_main_auto_batch_size_and_checkpoint_cleanup(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "images"
    output_dir = tmp_path / "features"
    _make_images(data_dir, n_images=3)

    args = _base_args(data_dir, output_dir)
    args[-1] = "auto"
    _run_main(monkeypatch, DummyModel(), *args, "--checkpoint")

    features = torch.load(output_dir / "fts.pth", weights_only=True)
    assert features.shape == (3, 3)
    assert not (output_dir / CHECKPOINT_FILENAME).exists()


def test_main_resume_after_interruption(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "images"
    output_dir = tmp_path / "features"
    _make_images(data_dir)

    args = _base_args(data_dir, output_dir)

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        _run_main(monkeypatch, FailAfterOneBatchModel(), *args, "--checkpoint")

    assert (output_dir / CHECKPOINT_FILENAME).is_file()

    _run_main(monkeypatch, DummyModel(), *args, "--resume")

    assert not (output_dir / CHECKPOINT_FILENAME).exists()
    resumed = np.load(output_dir / "fts.npy", allow_pickle=False)

    reference_dir = tmp_path / "reference"
    _run_main(monkeypatch, DummyModel(), *_base_args(data_dir, reference_dir))
    reference = np.load(reference_dir / "fts.npy", allow_pickle=False)

    assert np.array_equal(resumed, reference)
    with (output_dir / "img_list.json").open() as f:
        resumed_fnames = json.load(f)
    with (reference_dir / "img_list.json").open() as f:
        reference_fnames = json.load(f)
    assert resumed_fnames == reference_fnames
