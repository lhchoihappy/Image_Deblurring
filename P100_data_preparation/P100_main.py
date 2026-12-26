"""Stepwise conductor: python -m P100_data_preparation.P100_main --help"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from P000_common import config as codes
from P000_common.domain import make_result, warning
from P000_common.io import read_image, write_image, write_json

from . import domain, io
from .config import P100Config
from .providers import Aligner, OrbEccAligner


def prepare_gopro(cfg: P100Config, warnings: list) -> list[dict]:
    records, unpaired = io.discover_gopro(cfg.data_dir / "raw" / "gopro")
    warnings += [warning(codes.W_UNPAIRED_FILE, str(p)) for p in unpaired]
    if not records:
        warnings.append(warning(codes.W_EMPTY_SOURCE, "gopro"))
        return []
    records = io.spread_limit(records, cfg.gopro_limit)
    train_scenes = [r["scene"] for r in records if r["official"] == "train"]
    split_of = domain.split_scenes(train_scenes, cfg.val_fraction, cfg.seed)
    if len(set(train_scenes)) == 1:
        warnings.append(warning(codes.W_TOO_FEW_SCENES, "gopro: no validation split"))
    return [{
        "id": f"gopro/{r['official']}/{r['scene']}/{r['stem']}",
        "source": "gopro", "scene": r["scene"],
        "split": "test" if r["official"] == "test" else split_of[r["scene"]],
        "blur": _relative(cfg, r["blur"]), "sharp": _relative(cfg, r["sharp"]),
    } for r in records]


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


def prepare_phone(cfg: P100Config, aligner: Aligner, warnings: list) -> list[dict]:
    raw = cfg.data_dir / "raw" / "phone"
    pairs, unpaired = io.pair_by_stem(raw / "blur", raw / "sharp")
    warnings += [warning(codes.W_UNPAIRED_FILE, str(p)) for p in unpaired]
    for folder in (raw / "blur", raw / "sharp"):
        warnings += [warning(codes.W_UNSUPPORTED_FILE, str(p)) for p in io.list_unsupported(folder)]
    if not pairs:
        warnings.append(warning(codes.W_EMPTY_SOURCE, "phone"))
    out = cfg.data_dir / "processed" / "phone"
    entries = []
    for stem, blur_path, sharp_path in pairs:
        blurred = _shrink(read_image(blur_path), cfg.phone_max_side)
        sharp = _shrink(read_image(sharp_path), cfg.phone_max_side)
        if blurred.shape != sharp.shape:
            warnings.append(warning(codes.W_SIZE_MISMATCH, stem))
        result = aligner.align(blurred, sharp)
        if result is None:
            warnings.append(warning(codes.W_ALIGN_FAILED, stem))
            continue
        ok = result.score >= cfg.min_align_score
        if not ok:
            warnings.append(warning(codes.W_ALIGN_LOW_CONFIDENCE, f"{stem}: {result.score:.3f}"))
        write_image(out / "blur" / f"{stem}.png", result.blurred)
        write_image(out / "sharp" / f"{stem}.png", result.sharp)
        # 50/50 overlay: double edges reveal misalignment or moving objects
        write_image(out / "review" / f"{stem}.png", (result.blurred + result.sharp) / 2)
        entries.append({
            "id": f"phone/{stem}", "source": "phone", "scene": stem,
            "split": "real_test" if ok else "review",
            "blur": _relative(cfg, out / "blur" / f"{stem}.png"),
            "sharp": _relative(cfg, out / "sharp" / f"{stem}.png"),
            "align_score": round(result.score, 4),
        })
    return entries


def run(cfg: P100Config, aligner: Aligner | None = None) -> dict:
    aligner = aligner or OrbEccAligner()
    warnings: list = []
    print("Step 1/4: GoPro pairs")
    entries = prepare_gopro(cfg, warnings)
    print("Step 2/4: synthetic blur")
    entries += prepare_synthetic(cfg, warnings)
    print("Step 3/4: phone alignment")
    entries += prepare_phone(cfg, aligner, warnings)

    print("Step 4/4: manifest and result")
    out = cfg.data_dir / "processed"
    write_json(out / "manifest.json", {"root": "data_dir", "pairs": entries})
    counts: dict[str, int] = {}
    for e in entries:
        key = f"{e['source']}/{e['split']}"
        counts[key] = counts.get(key, 0) + 1
    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()}
    result = make_result(
        "P100", params, {"manifest": "processed/manifest.json", "counts": counts},
        warnings, models=[{"role": "aligner", "name": aligner.name}])
    write_json(out / "P100_result.json", result)
    print(f"Done: {counts or 'no pairs found'}, {len(warnings)} warning(s)")
    return result


def _relative(cfg: P100Config, path: Path) -> str:
    return path.relative_to(cfg.data_dir).as_posix()


def _shrink(image, max_side: int):
    scale = max_side / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main(argv: list[str] | None = None) -> None:
    default = P100Config()
    parser = argparse.ArgumentParser(description="P100 data preparation")
    parser.add_argument("--data-dir", type=Path, default=default.data_dir)
    parser.add_argument("--seed", type=int, default=default.seed)
    parser.add_argument("--gopro-limit", type=int, default=None)
    args = parser.parse_args(argv)
    run(P100Config(data_dir=args.data_dir, seed=args.seed, gopro_limit=args.gopro_limit))


if __name__ == "__main__":
    main()
