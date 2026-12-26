# /P100_data_preparation/io.py

from pathlib import Path

from P000_common.config import IMAGE_EXTENSIONS
from .config import OFFICIAL_SPLITS

def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if  p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def pair_by_stem(blur_dir: Path, sharp_dir: Path) -> tuple[list, list[Path]]:
    """ Matches blur and sharp images by stem name, returns (pairs, unpaired) """
    blur = {p.stem: p for p in list_images(blur_dir)}
    sharp = {p.stem: p for p in list_images(sharp_dir)}
    pairs = [(stem, blur[stem], sharp[stem]) for stem in sorted(blur.keys() & sharp.keys())]
    unpaired = [blur.get(stem) or sharp.get(stem) for stem in sorted(blur.keys() ^ sharp.keys())]
    return pairs, unpaired


def find_image_sets(folder: Path) -> dict[str, Path]:
    """ Accept one dataset folder, or a folder that holds several datasets. """
    def is_dataset(path: Path) -> bool:
        for split in OFFICIAL_SPLITS:
            split_root = path / split
            if (split_root / "blur").is_dir() or (split_root / "sharp").is_dir():
                return True
            if split_root.is_dir() and any(
                child.is_dir()
                and ((child / "blur").is_dir() or (child / "sharp").is_dir())
                for child in split_root.iterdir()
            ):
                return True
        return False

    if is_dataset(folder):
        return {folder.resolve().name: folder}
    if not folder.is_dir():
        return {}
    return {p.name: p for p in sorted(folder.iterdir()) if p.is_dir() and is_dataset(p)}


def discover_image_set(root: Path, block_size: int) -> tuple[list[dict], list[Path]]:
    """Read flat split folders or per-scene split folders."""
    records = []
    unpaired = []
    for official in OFFICIAL_SPLITS:
        split_root = root / official
        if not split_root.is_dir():
            continue

        # Flat layout: <split>/{blur,sharp}/<image>
        flat_blur = split_root / "blur"
        flat_sharp = split_root / "sharp"
        if flat_blur.is_dir() or flat_sharp.is_dir():
            pairs, missing = pair_by_stem(flat_blur, flat_sharp)
            unpaired += missing
            for i, (stem, blur, sharp) in enumerate(pairs):
                records.append({
                    "official": official,
                    "block": f"block{i // block_size:04d}",
                    "stem": stem,
                    "blur": blur,
                    "sharp": sharp,
                })

        # Scene layout: <split>/<scene>/{blur,sharp}/<image>
        for scene_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            if scene_dir.name in {"blur", "sharp"}:
                continue
            blur_dir = scene_dir / "blur"
            sharp_dir = scene_dir / "sharp"
            if not blur_dir.is_dir() and not sharp_dir.is_dir():
                continue
            pairs, missing = pair_by_stem(blur_dir, sharp_dir)
            unpaired += missing
            for stem, blur, sharp in pairs:
                records.append({
                    "official": official,
                    "block": scene_dir.name,
                    "stem": stem,
                    "blur": blur,
                    "sharp": sharp,
                })
    return records, unpaired


def spread_limit(records: list[dict], limit: int | None) -> list[dict]:
    """Take up to `limit` records per official split, round-robin over scenes."""
    if limit is None:
        return records
    selected = []
    for official in dict.fromkeys(r["official"] for r in records):
        blocks: dict[str, list] = {}
        for record in records:
            if record["official"] == official:
                blocks.setdefault(record["block"], []).append(record)
        ranked = [(i, name, r) for name, items in blocks.items() for i, r in enumerate(items)]
        selected += [r for _, _, r in sorted(ranked, key=lambda t: t[:2])[:limit]]
    return selected

