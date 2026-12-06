# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.image_folder import ImageFolder


def collate_fn(batch: list) -> torch.Tensor:
    """Collate function for data loader. Stacks images into a single tensor."""
    return torch.stack(batch)


def get_dataloader(
    data_dir: str | Path,
    transform: Callable,
    batch_size: int = 128,
    num_workers: int = 2,
    collate_fn: Callable = collate_fn,
) -> DataLoader:
    """Get dataloader for the images in the data_dir."""
    dataset = ImageFolder(data_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
    return dataloader
