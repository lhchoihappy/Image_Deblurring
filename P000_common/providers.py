from typing import Protocol

import numpy as np


class Restorer(Protocol):
    """Contract for every deblurring method. Images are RGB float32 in [0, 1]."""

    name: str

    def restore(self, blurred: np.ndarray) -> np.ndarray: ...


class IdentityRestorer:
    """Returns the input unchanged: the score floor and an offline test double."""

    name = "identity"

    def restore(self, blurred: np.ndarray) -> np.ndarray:
        return blurred.copy()
