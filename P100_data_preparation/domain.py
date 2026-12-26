import zlib

import cv2
import numpy as np


# ---------- synthetic blur ----------
def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    size = length | 1  # force odd
    centre = size // 2
    kernel = np.zeros((size, size), np.float32)
    cv2.line(kernel, (0, centre), (size - 1, centre), 1.0, 1)
    rotation = cv2.getRotationMatrix2D((centre, centre), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (size, size))
    return kernel / kernel.sum()


def gaussian_kernel(sigma: float) -> np.ndarray:
    size = int(6 * sigma) | 1
    one_d = cv2.getGaussianKernel(size, sigma)
    return (one_d @ one_d.T).astype(np.float32)


def disk_kernel(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = (x * x + y * y <= radius * radius).astype(np.float32)
    return kernel / kernel.sum()


def rng_for(seed: int, name: str) -> np.random.Generator:
    """Per-image generator, so adding files does not change earlier results."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def random_kernel(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    kind = str(rng.choice(["motion", "gaussian", "disk"]))
    if kind == "motion":
        spec = {"length": int(rng.integers(7, 26)), "angle_deg": float(rng.uniform(0, 180))}
        return motion_kernel(**spec), {"type": kind, **spec}
    if kind == "gaussian":
        spec = {"sigma": float(rng.uniform(1.0, 3.0))}
        return gaussian_kernel(**spec), {"type": kind, **spec}
    spec = {"radius": int(rng.integers(2, 8))}
    return disk_kernel(**spec), {"type": kind, **spec}


def apply_blur(sharp: np.ndarray, kernel: np.ndarray, noise_sigma: float,
               rng: np.random.Generator) -> np.ndarray:
    # filter2D performs correlation, so we have to flip the kernel to perform convolution
    blurred = cv2.filter2D(sharp, -1, cv2.flip(kernel, -1), borderType=cv2.BORDER_REFLECT)
    noise = rng.normal(0, noise_sigma, blurred.shape)
    return np.clip(blurred + noise, 0, 1).astype(np.float32)


# ---------- splits ----------
def split_scenes(scenes: list[str], val_fraction: float, seed: int) -> dict[str, str]:
    """Assign whole scenes to train or val, so near-identical frames never leak."""
    ordered = sorted(set(scenes))
    if len(ordered) < 2 or val_fraction <= 0:
        return {s: "train" for s in ordered}
    n_val = min(len(ordered) - 1, max(1, round(len(ordered) * val_fraction)))
    order = np.random.default_rng(seed).permutation(len(ordered))
    val = {ordered[i] for i in order[:n_val]}
    return {s: "val" if s in val else "train" for s in ordered}
