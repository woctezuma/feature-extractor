import argparse


def parse_batch_size(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        batch_size = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid batch size: {value!r}. Expected a positive integer or 'auto'."
        )
    if batch_size <= 0:
        raise argparse.ArgumentTypeError(
            f"Invalid batch size: {value!r}. Expected a positive integer or 'auto'."
        )
    return batch_size


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default='features',
        help="The path to the output folder where features will be saved.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="images",
        help="The path to the input folder where images are stored.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="The device to run the model on, e.g. 'cuda', 'cuda:0', or 'cpu'. Defaults to CUDA if available, else CPU.",
    )
    parser.add_argument(
        "--batch_size",
        type=parse_batch_size,
        default=256,
        help="Batch size, or 'auto' to pick the largest batch fitting in device memory.",
    )
    parser.add_argument(
        "--model_repo",
        type=str,
        default="facebookresearch/dinov2",
        help="A github repo with format `repo_owner/repo_name`, for example ‘pytorch/vision’.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="dinov2_vits14",
        help="The name of a callable (entrypoint) defined in the repo’s hubconf.py.",
    )
    parser.add_argument(
        "--resize_size",
        type=int,
        default=256,
        help="Desired image output size after the resize.",
    )
    parser.add_argument(
        "--keep_ratio",
        action="store_true",
        help="Whether to keep the image ratio: the smallest image side will match `resize_size`.",
    )
    parser.add_argument(
        "--crop_size",
        type=int,
        default=224,
        help="Desired image output size after the center-crop.",
    )
    parser.add_argument(
        "--torch_features",
        type=str,
        default="fts.pth",
        help="An output file with the features in PyTorch format.",
    )
    parser.add_argument(
        "--numpy_features",
        type=str,
        default="fts.npy",
        help="An output file with the features in NumPy format.",
    )
    parser.add_argument(
        "--img_list",
        type=str,
        default="img_list.json",
        help="An output file with the list of image paths corresponding to the features.",
    )
    parser.add_argument(
        "--npz_features",
        type=str,
        default="fts.npz",
        help="An output file consolidating features, image paths, and extraction metadata in NumPy NPZ format. Empty string disables it.",
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Whether to save a checkpoint after each batch in the output folder, so an interrupted extraction can resume.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Whether to resume from the checkpoint in the output folder if it exists. Implies --checkpoint.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Whether to increase output verbosity.",
    )

    return parser
