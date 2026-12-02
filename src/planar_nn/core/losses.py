from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Loss(Protocol):
    """Абстракция функции стоимости (OCP, DIP)."""

    def compute(
        self,
        Y_hat: NDArray[np.float64],
        Y: NDArray[np.float64],
    ) -> float: ...

    def gradient(
        self,
        Y_hat: NDArray[np.float64],
        Y: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...

class BinaryCrossEntropy:
    """Бинарная кросс-энтропия (по конвенции Andrew Ng)."""

    def __init__(self, eps: float = 1e-12) -> None:
        self.eps = eps

    def compute(
        self,
        Y_hat: NDArray[np.float64],
        Y: NDArray[np.float64],
    ) -> float:
        Y_hat_clipped = np.clip(Y_hat, self.eps, 1.0 - self.eps)
        cost = -np.mean(
            Y * np.log(Y_hat_clipped) + (1.0 - Y) * np.log(1.0 - Y_hat_clipped)
        )
        return float(cost)

    def gradient(
        self,
        Y_hat: NDArray[np.float64],
        Y: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        Y_hat_clipped = np.clip(Y_hat, self.eps, 1.0 - self.eps)
        return -(Y / Y_hat_clipped - (1.0 - Y) / (1.0 - Y_hat_clipped))