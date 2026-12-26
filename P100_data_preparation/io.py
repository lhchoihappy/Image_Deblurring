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


def discover_image_set(root: Path, block_size: int) -> tuple[list[dict], list[Path]]:
    """Expects root/<official>/{blur,sharp}/<image>"""
    records = []
    unpaired = []
    for official in OFFICIAL_SPLITS:
        blur_dir = root / official / "blur"
        sharp_dir = root / official / "sharp"
        pairs, missing = pair_by_stem(blur_dir, sharp_dir)
        unpaired += missing
        for i, (stem, blur, sharp) in enumerate(pairs):
            records += [{
                "official": official, 
                "block": f"block{i // block_size:04d}",
                "stem": stem,
                "blur": blur,
                "sharp": sharp
            }]        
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

