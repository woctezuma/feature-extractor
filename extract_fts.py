# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
from pathlib import Path

import numpy as np
import torch

from src.dataloader_utils import get_dataloader
from src.device_utils import get_device
from src.feature_utils import extract_features
from src.numpy_utils import save_as_numpy_file
from src.parser_utils import get_parser
from src.transform_utils import get_transform


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    params = get_parser().parse_args()
    logging.info(f"__log__:{json.dumps(vars(params))}")

    data_dir = Path(params.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {data_dir}")

    logging.info("Creating output directory...")
    Path(params.output_dir).mkdir(parents=True, exist_ok=True)

    logging.info("Building backbone...")
    try:
        model = torch.hub.load(params.model_repo, params.model_name)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{params.model_name}' from '{params.model_repo}': {e}"
        ) from e
    model.to(get_device(params.device))

    logging.info("Creating dataloader...")
    img_loader = get_dataloader(
        params.data_dir,
        get_transform(params.resize_size, params.keep_ratio, params.crop_size),
        batch_size=params.batch_size,
        collate_fn=None,
    )

    logging.info("Extracting features...")
    features, sample_fnames = extract_features(
        model,
        img_loader,
        params.batch_size,
        verbose=params.verbose,
        device_arg=params.device,
    )

    logging.info("Saving features...")
    torch.save(features, Path(params.output_dir) / params.torch_features)

    fname = Path(params.output_dir) / params.numpy_features
    save_as_numpy_file(fname, features, np.float16)

    logging.info("Saving sample names...")
    with (Path(params.output_dir) / params.img_list).open('w') as f:
        json.dump(sample_fnames, f)


if __name__ == '__main__':
    main()
