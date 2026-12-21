import json
from pathlib import Path

import numpy as np


def save_as_numpy_file(fname: str | Path, data, dtype) -> None:
    np.save(fname, np.asarray(data, dtype=dtype), allow_pickle=False)


def save_as_npz_file(
    fname: str | Path,
    data,
    sample_fnames: list[str],
    metadata: dict,
    dtype=np.float16,
) -> None:
    """Save features, image paths, and extraction metadata in a single NPZ file."""
    np.savez(
        fname,
        features=np.asarray(data, dtype=dtype),
        image_paths=np.asarray(sample_fnames),
        metadata=np.asarray(json.dumps(metadata)),
        allow_pickle=False,
    )
