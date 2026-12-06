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
