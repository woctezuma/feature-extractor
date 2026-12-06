from pathlib import Path

import numpy as np
import torch

from src.numpy_utils import save_as_numpy_file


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
