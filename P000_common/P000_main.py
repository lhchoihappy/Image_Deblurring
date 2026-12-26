"""Self-check of the shared contracts: python -m P000_common.P000_main"""
import numpy as np

from .domain import psnr, ssim
from .providers import IdentityRestorer


def main() -> None:
    sharp = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    restored = IdentityRestorer().restore(sharp)
    print(f"Step 1 restorer OK: shape={restored.shape}")
    print(f"Step 2 metrics OK: psnr={psnr(sharp, restored)}, ssim={ssim(sharp, restored):.3f}")


if __name__ == "__main__":
    main()
