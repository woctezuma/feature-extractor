import logging

import torch
import tqdm
from torch.utils.data import DataLoader

from src.device_utils import get_device


def extract_features(
    model: torch.nn.Module,
    img_loader: DataLoader,
    batch_size: int,
    verbose: bool = True,
    device_arg: str | None = None,
) -> tuple[torch.Tensor, list[str]]:
    device = get_device(device_arg)

    features = []
    sample_fnames = []

    with torch.no_grad():
        for ii, imgs in enumerate(tqdm.tqdm(img_loader)):
            if verbose:
                logging.info(f"Extraction of batch n\u00b0{ii}.")
            if isinstance(imgs, list):
                imgs = torch.stack(imgs)
            fts = model(imgs.to(device))
            features.append(fts.cpu())
            sample_fnames += [
                img_loader.dataset.samples[ii * batch_size + jj]
                for jj in range(fts.shape[0])
            ]

    features = torch.concat(features, dim=0)

    return features, sample_fnames
