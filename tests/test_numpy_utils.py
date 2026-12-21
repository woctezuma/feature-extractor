import json
from pathlib import Path

import numpy as np
import torch

from src.numpy_utils import save_as_npz_file, save_as_numpy_file


def test_save_as_numpy_file_torch_tensor(tmp_path: Path):
    data = torch.randn(4, 8).numpy()
    fname = tmp_path / "fts.npy"
    save_as_numpy_file(fname, data, np.float16)
    loaded = np.load(fname, allow_pickle=False)
    assert loaded.dtype == np.float16
    assert loaded.shape == (4, 8)


def test_save_as_numpy_file_accepts_str_path(tmp_path: Path):
    data = np.random.randn(3, 5).astype(np.float32)
    fname = str(tmp_path / "arr.npy")
    save_as_numpy_file(fname, data, np.float32)
    loaded = np.load(fname, allow_pickle=False)
    assert loaded.shape == (3, 5)


def test_save_as_npz_file(tmp_path: Path):
    data = torch.randn(4, 8)
    fnames = [f"img_{i}.jpg" for i in range(4)]
    metadata = {"model_name": "dummy", "crop_size": 16}
    fname = tmp_path / "fts.npz"
    save_as_npz_file(fname, data, fnames, metadata, np.float16)
    with np.load(fname, allow_pickle=False) as loaded:
        assert loaded["features"].dtype == np.float16
        assert loaded["features"].shape == (4, 8)
        assert loaded["image_paths"].tolist() == fnames
        assert json.loads(str(loaded["metadata"])) == metadata


def test_save_as_npz_file_accepts_str_path(tmp_path: Path):
    data = np.random.randn(3, 5).astype(np.float32)
    fname = str(tmp_path / "fts.npz")
    save_as_npz_file(fname, data, ["a.jpg", "b.jpg", "c.jpg"], {}, np.float32)
    with np.load(fname, allow_pickle=False) as loaded:
        assert loaded["features"].shape == (3, 5)
