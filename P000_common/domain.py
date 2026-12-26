from datetime import datetime, timezone

import numpy as np
from skimage.metrics import structural_similarity

from .config import SCHEMA_VERSION


def warning(code: str, detail: str = "") -> dict:
    return {"code": code, "detail": detail}


def make_result(stage: str, params: dict, outputs: dict,
                warnings: list | None = None, models: list | None = None) -> dict:
    """ Build the JSON document every stage writes to disk. """
    return {
        "metadata": {
            "stage": stage,
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "models": models or [],
        "params": params,
        "warnings": warnings or [],
        "outputs": outputs,
    }


def psnr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (PSNR) in dB for images in [0, 1]. Identical images give infinity."""
    _check_shapes(reference, estimate)
    mse = float(np.mean((reference.astype(np.float64) - estimate.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def ssim(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Structural Similarity Index (SSIM) in [0, 1] for images in [0, 1]. Identical images give 1.0."""
    _check_shapes(reference, estimate)
    return float(structural_similarity(reference, estimate, data_range=1.0, channel_axis=2))


def _check_shapes(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
