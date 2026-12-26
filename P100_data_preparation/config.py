from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class P100Config:
    data_dir: Path = Path("data")
    seed: int = 42
    val_fraction: float = 0.1
    gopro_limit: int | None = None   # per official split; None = all
    phone_max_side: int = 1600       # downscale large phone photos
    min_align_score: float = 0.80    # correlation below this needs review
    noise_sigma: float = 0.005       # synthetic noise, image range [0, 1]
