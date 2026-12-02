from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from planar_nn.core.layers import Layer


class NeuralNetwork:
    """Глубокая L-слойная нейронная сеть."""

    def __init__(self, layers: Sequence[Layer]) -> None:
        if not layers:
            raise ValueError("NeuralNetwork requires at least one layer.")
        self.layers: tuple[Layer, ...] = tuple(layers)

    def forward(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, dA_last: NDArray[np.float64]) -> None:
        dA = dA_last
        for layer in reversed(self.layers):
            dA = layer.backward(dA)

    def step(self, learning_rate: float) -> None:
        for layer in self.layers:
            layer.update(learning_rate)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.forward(X)

    def predict(
        self,
        X: NDArray[np.float64],
        threshold: float = 0.5,
    ) -> NDArray[np.float64]:
        probs = self.predict_proba(X)
        return (probs > threshold).astype(np.float64)