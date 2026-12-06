from pathlib import Path

from PIL import Image

from src.image_folder import ImageFolder, get_image_paths


def _make_image(path: Path, size=(32, 32)):
    img = Image.new("RGB", size, color=(128, 64, 200))
    img.save(path)


def test_get_image_paths_finds_images(tmp_path: Path):
    _make_image(tmp_path / "a.jpg")
    _make_image(tmp_path / "b.png")
    (tmp_path / "not_an_image.txt").write_text("hello")
    paths = get_image_paths(str(tmp_path))
    assert len(paths) == 2
    assert all(p.endswith((".jpg", ".png")) for p in paths)


def test_image_folder_len(tmp_path: Path):
    _make_image(tmp_path / "x.jpg")
    _make_image(tmp_path / "y.jpg")
    ds = ImageFolder(str(tmp_path))
    assert len(ds) == 2


def test_image_folder_getitem_no_transform(tmp_path: Path):
    _make_image(tmp_path / "x.jpg")
    ds = ImageFolder(str(tmp_path))
    img = ds[0]
    assert img.size == (32, 32)
