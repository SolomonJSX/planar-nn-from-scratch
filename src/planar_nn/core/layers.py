from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from planar_nn.core.activations import Activation


class Layer(Protocol):
    """Абстракция слоя нейронной сети (OCP, LSP)."""

    def forward(self, A_prev: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def backward(self, dA: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def update(self, learning_rate: float) -> None: ...


class DenseLayer:
    """Полносвязный слой L-слойной нейросети."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        activation: Activation,
        weight_scale: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if n_in <= 0 or n_out <= 0:
            raise ValueError("n_in and n_out must be positive integers.")

        generator = rng if rng is not None else np.random.default_rng()
        scale = weight_scale if weight_scale is not None else float(np.sqrt(1.0 / n_in))

        self.W: NDArray[np.float64] = (
            generator.standard_normal((n_out, n_in)) * scale
        )
        self.b: NDArray[np.float64] = np.zeros((n_out, 1), dtype=np.float64)
        self.activation = activation

        self._A_prev: NDArray[np.float64] | None = None
        self._Z: NDArray[np.float64] | None = None
        self._dW: NDArray[np.float64] | None = None
        self._db: NDArray[np.float64] | None = None

    def forward(self, A_prev: NDArray[np.float64]) -> NDArray[np.float64]:
        self._A_prev = A_prev
        self._Z = self.W @ A_prev + self.b
        return self.activation.forward(self._Z)

    def backward(self, dA: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._A_prev is None or self._Z is None:
            raise RuntimeError("forward() must be called before backward().")

        m = self._A_prev.shape[1]
        dZ = self.activation.backward(dA, self._Z)

        self._dW = (1.0 / m) * (dZ @ self._A_prev.T)
        self._db = (1.0 / m) * np.sum(dZ, axis=1, keepdims=True)
        return self.W.T @ dZ

    def update(self, learning_rate: float) -> None:
        if self._dW is None or self._db is None:
            raise RuntimeError("backward() must be called before update().")

        self.W -= learning_rate * self._dW
        self.b -= learning_rate * self._db