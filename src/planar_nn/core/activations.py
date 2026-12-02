from typing import Protocol
import numpy as np
from numpy.typing import NDArray

class Activation(Protocol):
    """Единый интерфейс функции активации ()"""

    def forward(self, Z: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def backward(
            self, 
            dA: NDArray[np.float64],
            Z: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...

class Sigmoid:

    def forward(self, Z: NDArray[np.float64]) -> NDArray[np.float64]:
        Z_clipped = np.clip(Z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-Z_clipped))

    def backward(
        self,
        dA: NDArray[np.float64],
        Z: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        s = self.forward(Z)
        return dA * s * (1.0 - s)


class Tanh:

    def forward(self, Z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.tanh(Z)

    def backward(
        self,
        dA: NDArray[np.float64],
        Z: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        a = self.forward(Z)
        return dA * (1.0 - a**2)


class ReLU:
    """Rectified Linear Unit для скрытых слоёв глубокой сети."""

    def forward(self, Z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(0.0, Z)

    def backward(
        self,
        dA: NDArray[np.float64],
        Z: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return dA * (Z > 0).astype(np.float64)