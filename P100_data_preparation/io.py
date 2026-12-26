from pathlib import Path

from P000_common.config import IMAGE_EXTENSIONS


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def list_unsupported(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith(".")
                  and p.suffix.lower() not in IMAGE_EXTENSIONS)


def pair_by_stem(blur_dir: Path, sharp_dir: Path) -> tuple[list, list[Path]]:
    blur = {p.stem: p for p in list_images(blur_dir)}
    sharp = {p.stem: p for p in list_images(sharp_dir)}
    pairs = [(stem, blur[stem], sharp[stem]) for stem in sorted(blur.keys() & sharp.keys())]
    unpaired = [blur.get(s) or sharp.get(s) for s in sorted(blur.keys() ^ sharp.keys())]
    return pairs, unpaired


def discover_gopro(root: Path) -> tuple[list[dict], list[Path]]:
    """Expects root/{train,test}/<scene>/{blur,sharp}/<frame>.png"""
    records, unpaired = [], []
    for official in ("train", "test"):
        split_dir = root / official
        if not split_dir.is_dir():
            continue
        for scene in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            pairs, missing = pair_by_stem(scene / "blur", scene / "sharp")
            unpaired += missing
            records += [{"official": official, "scene": scene.name, "stem": stem,
                         "blur": b, "sharp": s} for stem, b, s in pairs]
    return records, unpaired


def spread_limit(records: list[dict], limit: int | None) -> list[dict]:
    """Take up to `limit` records per official split, round-robin over scenes."""
    if limit is None:
        return records
    selected = []
    for official in ("train", "test"):
        scenes: dict[str, list] = {}
        for record in records:
            if record["official"] == official:
                scenes.setdefault(record["scene"], []).append(record)
        ranked = [(i, name, r) for name, items in scenes.items() for i, r in enumerate(items)]
        selected += [r for _, _, r in sorted(ranked, key=lambda t: t[:2])[:limit]]
    return selected
