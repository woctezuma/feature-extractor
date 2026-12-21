import pytest

from src.parser_utils import get_parser


def test_parser_defaults():
    parser = get_parser()
    args = parser.parse_args([])
    assert args.output_dir == "features"
    assert args.data_dir == "images"
    assert args.batch_size == 256
    assert args.model_repo == "facebookresearch/dinov2"
    assert args.model_name == "dinov2_vits14"
    assert args.resize_size == 256
    assert args.crop_size == 224
    assert args.device is None
    assert args.verbose is False


def test_parser_device_arg():
    parser = get_parser()
    args = parser.parse_args(["--device", "cpu"])
    assert args.device == "cpu"


def test_parser_keep_ratio_flag():
    parser = get_parser()
    args = parser.parse_args(["--keep_ratio"])
    assert args.keep_ratio is True


def test_parser_batch_size_auto():
    parser = get_parser()
    args = parser.parse_args(["--batch_size", "auto"])
    assert args.batch_size == "auto"


def test_parser_batch_size_integer_stays_int():
    parser = get_parser()
    args = parser.parse_args(["--batch_size", "32"])
    assert args.batch_size == 32


def test_parser_batch_size_invalid():
    parser = get_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--batch_size", "nope"])


def test_parser_new_output_and_checkpoint_defaults():
    parser = get_parser()
    args = parser.parse_args([])
    assert args.npz_features == "fts.npz"
    assert args.checkpoint is False
    assert args.resume is False


def test_parser_checkpoint_and_resume_flags():
    parser = get_parser()
    args = parser.parse_args(["--checkpoint", "--resume", "--npz_features", ""])
    assert args.checkpoint is True
    assert args.resume is True
    assert args.npz_features == ""
