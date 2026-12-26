# /P100_data_preparation/P100_main.py

import argparse
from pathlib import Path

import cv2
import numpy as np

from P000_common import config as codes
from P000_common.domain import make_result, warning
from P000_common.io import read_image, write_image, write_json

from . import domain, io
from .config import DATASETS, OFFICIAL_SPLITS, P100Config

def prepare_image_set(cfg: P100Config, name: str, warnings: list) -> list[dict]:
    root = (cfg.dblur_dir or cfg.data_dir / "raw" / "DBlur") / name
    records, unpaired = io.discover_image_set(root, cfg.block_size)
    warnings += [warning(codes.W_UNPAIRED_FILE, str(p)) for p in unpaired]
    if not records:
        warnings.append(warning(codes.W_EMPTY_SOURCE, name))
        return []
    records = io.spread_limit(records, cfg.image_set_limit)

    # Use the official validation folder if there is one, else carve it from train
    split_of = {}
    if not any(r["official"] == "validation" for r in records):
        blocks = [r["block"] for r in records if r["official"] == "train"]
        split_of = domain.split_scenes(blocks, cfg.val_fraction, cfg.seed)
        if len(set(blocks)) == 1:
            warnings.append(warning(codes.W_TOO_FEW_SCENES, f"{name}: no validation split"))

    entries = []
    for r in records:
        split = OFFICIAL_SPLITS[r["official"]]
        if split == "train":
            split = split_of.get(r["block"], "train")
        entries.append({
            "id": f"{name}/{r['official']}/{r['stem']}",
            "source": name, "scene": r["block"], "split": split,
            "blur": _relative(cfg, r["blur"]), "sharp": _relative(cfg, r["sharp"]),
        })
    return entries


def prepare_synthetic(cfg: P100Config, warnings: list) -> list[dict]:
    images = io.list_images(cfg.data_dir / "raw" / "sharp_only")
    if not images:
        warnings.append(warning(codes.W_EMPTY_SOURCE, "sharp_only"))
        return []
    split_of = domain.split_scenes([p.name for p in images], cfg.val_fraction, cfg.seed)
    out = cfg.data_dir / "processed" / "synthetic"
    entries = []
    for path in images:
        rng = domain.rng_for(cfg.seed, path.name)
        sharp = read_image(path)
        kernel, spec = domain.random_kernel(rng)
        blurred = domain.apply_blur(sharp, kernel, cfg.noise_sigma, rng)
        name = f"{path.stem}_{path.suffix[1:].lower()}"
        write_image(out / "blur" / f"{name}.png", blurred)
        (out / "kernel").mkdir(parents=True, exist_ok=True)
        np.save(out / "kernel" / f"{name}.npy", kernel)
        entries.append({
            "id": f"synthetic/{name}", "source": "synthetic", "scene": path.name,
            "split": split_of[path.name],
            "blur": _relative(cfg, out / "blur" / f"{name}.png"),
            "sharp": _relative(cfg, path),
            "kernel": _relative(cfg, out / "kernel" / f"{name}.npy"),
            "blur_spec": {**spec, "noise_sigma": cfg.noise_sigma},
        })
    return entries


def run(cfg: P100Config) -> dict:
    warnings: list = []
    print("Step 1/3: paired image sets")
    entries = []
    for name in cfg.image_sets:
        entries += prepare_image_set(cfg, name, warnings)

    print("Step 2/3: synthetic blur")
    entries += prepare_synthetic(cfg, warnings)
    print("Step 3/3: manifest and result")
    out = cfg.data_dir / "processed"
    write_json(out / "manifest.json", {"root": "data_dir", "pairs": entries})
    counts: dict[str, int] = {}
    for e in entries:
        key = f"{e['source']}/{e['split']}"
        counts[key] = counts.get(key, 0) + 1
    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()}
    result = make_result(
        "P100", params, {"manifest": "processed/manifest.json", "counts": counts},
        warnings=warnings)
    write_json(out / "P100_result.json", result)
    print(f"Done: {counts or 'no pairs found'}, {len(warnings)} warning(s)")
    return result


def _relative(cfg: P100Config, path: Path) -> str:
    if path.is_relative_to(cfg.data_dir):
        return path.relative_to(cfg.data_dir).as_posix
    return path.relative_to().as_posix()


def main(argv: list[str] | None = None) -> None:
    default = P100Config()
    parser = argparse.ArgumentParser(description="P100 data preparation")
    parser.add_argument("--data-dir", type=Path, default=default.data_dir)
    parser.add_argument("--dblur-dir", type=Path, default=None)
    parser.add_argument("--image-set", action="append", choices=DATASETS,
                        help="repeat to choose several; default is all")
    parser.add_argument("--image-set-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=default.seed)
    args = parser.parse_args(argv)
    run(P100Config(
        data_dir=args.data_dir, 
        dblur_dir=args.dblur_dir,
        seed=args.seed, 
        image_set_limit=args.image_set_limit,
        image_sets=tuple(args.image_set or DATASETS)))


if __name__ == "__main__":
    main()
