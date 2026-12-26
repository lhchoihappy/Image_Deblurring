import cv2
import numpy as np

from P000_common.domain import psnr
from P000_common.io import read_image, read_json, write_image
from P100_data_preparation import domain
from P100_data_preparation.config import P100Config
from P100_data_preparation.P100_main import run
from P100_data_preparation.providers import IdentityAligner, OrbEccAligner


def textured(h=320, w=420, seed=1):
    rng = np.random.default_rng(seed)
    image = np.full((h, w, 3), 0.5, np.float32)
    for _ in range(250):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        colour = tuple(float(c) for c in rng.random(3))
        cv2.rectangle(image, (x, y), (x + int(rng.integers(5, 40)), y + int(rng.integers(5, 40))),
                      colour, -1)
    return image


def test_psnr_known_value():
    a = np.zeros((8, 8, 3), np.float32)
    assert abs(psnr(a, a + 0.1) - 20.0) < 1e-4


def test_kernels_are_normalised():
    for kernel in (domain.motion_kernel(15, 30), domain.gaussian_kernel(2), domain.disk_kernel(4)):
        assert abs(kernel.sum() - 1) < 1e-5


def test_split_keeps_scenes_disjoint_and_repeatable():
    scenes = ["a", "a", "b", "c", "c"]
    first = domain.split_scenes(scenes, 0.3, 42)
    assert first == domain.split_scenes(scenes, 0.3, 42)
    assert set(first.values()) == {"train", "val"}


def test_alignment_recovers_a_shifted_view():
    sharp = textured()
    matrix = np.float32([[1, 0.01, 9], [-0.01, 1, -6]])
    moved = cv2.warpAffine(sharp, matrix, (420, 320), borderMode=cv2.BORDER_REFLECT)
    blurred = cv2.GaussianBlur(moved, (0, 0), 1.5)
    result = OrbEccAligner().align(blurred, sharp)
    assert result is not None and result.score > 0.95
    assert result.blurred.shape == result.sharp.shape


def test_full_stage_offline(tmp_path):
    for official, scene in [("train", "s1"), ("train", "s2"), ("test", "s3")]:
        for kind in ("blur", "sharp"):
            write_image(tmp_path / "raw/gopro" / official / scene / kind / "1.png", textured(64, 64))
    write_image(tmp_path / "raw/sharp_only/a.png", textured(64, 64))
    write_image(tmp_path / "raw/phone/blur/1.png", textured(64, 64))
    write_image(tmp_path / "raw/phone/sharp/1.png", textured(64, 64))

    result = run(P100Config(data_dir=tmp_path, val_fraction=0.5), IdentityAligner())

    pairs = read_json(tmp_path / result["outputs"]["manifest"])["pairs"]
    assert {p["split"] for p in pairs} == {"train", "val", "test", "real_test"}
    for p in pairs:
        assert read_image(tmp_path / p["blur"]).shape == read_image(tmp_path / p["sharp"]).shape


def test_empty_data_dir_warns(tmp_path):
    result = run(P100Config(data_dir=tmp_path), IdentityAligner())
    assert [w["code"] for w in result["warnings"]] == ["W_EMPTY_SOURCE"] * 3
