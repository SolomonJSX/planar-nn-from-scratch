from dataclasses import dataclass
from typing import Protocol
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True)
class Dataset:
    """Контейнер для признаков X (n_x, m) и меток Y (1, m)."""
    X: NDArray[np.float64]
    Y: NDArray[np.float64]

class DatasetGenerator(Protocol):
    """Абстракция источника данных (DIP)"""
    def generate(self) -> Dataset: ...

class PlanarDatasetGenerator:
    """Генератор нелийнейного 2D-датасета 'цветок' (Planar Data)."""

    def __init__(
            self,
            n_samples: int = 400,
            noise: float = 0.2,
            seed: int | None = 1
            ) -> None:
        if n_samples < 2 or n_samples % 2 != 0:
            raise ValueError("n_samples must be an even integer >= 2.")

        self.n_samples = n_samples
        self.noise = noise
        self.seed = seed

    def generate(self) -> Dataset:
        rng = np.random.default_rng(self.seed)
        m = self.n_samples

        n_per_class = m // 2

        d = 2

        a = 4.0

        X = np.zeros((m, d), dtype=np.float64)
        Y = np.zeros((m, 1), dtype=np.float64)

        for j in range(2):
            ix = range(n_per_class * j, n_per_class * (j + 1))
            t = np.linspace(j * 3.12, (j + 1) * 3.12, n_per_class) + (
                rng.standard_normal(n_per_class) * self.noise
            )
            r = a * np.sin(4.0 * t) + (rng.standard_normal(n_per_class) * self.noise)
            X[ix] = np.column_stack((r * np.sin(t), r * np.cos(t)))
            Y[ix] = float(j)

        return Dataset(X = X.T, Y = Y.T)