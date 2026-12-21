import logging
from pathlib import Path

import torch
import tqdm
from torch.utils.data import DataLoader

from src.device_utils import get_device


def save_checkpoint(
    checkpoint_path: str | Path,
    features: list[torch.Tensor],
    sample_fnames: list[str],
    batches_done: int,
) -> None:
    """Atomically save the extraction state so an interrupted run can resume."""
    checkpoint_path = Path(checkpoint_path)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(
        {
            "features": features,
            "sample_fnames": sample_fnames,
            "batches_done": batches_done,
        },
        tmp_path,
    )
    tmp_path.replace(checkpoint_path)


def load_checkpoint(checkpoint_path: str | Path) -> tuple[list[torch.Tensor], list[str], int]:
    state = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    return state["features"], state["sample_fnames"], state["batches_done"]


def extract_features(
    model: torch.nn.Module,
    img_loader: DataLoader,
    batch_size: int,
    verbose: bool = True,
    device_arg: str | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
) -> tuple[torch.Tensor, list[str]]:
    device = get_device(device_arg)

    features = []
    sample_fnames = []
    start_batch = 0

    if resume and checkpoint_path is not None and Path(checkpoint_path).is_file():
        features, sample_fnames, start_batch = load_checkpoint(checkpoint_path)
        logging.info(f"Resuming from checkpoint: {start_batch} batch(es) already extracted.")

    with torch.no_grad():
        for ii, imgs in enumerate(tqdm.tqdm(img_loader)):
            if ii < start_batch:
                continue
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
            if checkpoint_path is not None:
                save_checkpoint(checkpoint_path, features, sample_fnames, ii + 1)

    features = torch.concat(features, dim=0)

    return features, sample_fnames
