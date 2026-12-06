from pathlib import Path

import numpy as np


def save_as_numpy_file(fname: str | Path, data, dtype) -> None:
    np.save(fname, np.asarray(data, dtype=dtype), allow_pickle=False)
