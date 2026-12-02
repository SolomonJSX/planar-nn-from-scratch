from dataclasses import dataclass

import numpy as np

from planar_nn.core.losses import Loss
from planar_nn.core.network import NeuralNetwork
from planar_nn.data.planar import Dataset


@dataclass(frozen=True)
class TrainingHistory:
    """История обучения и итоговая метрика качества."""

    iterations: list[int]
    costs: list[float]
    train_accuracy: float


class Trainer:
    """Оркестратор цикла обучения нейросети."""

    def __init__(
        self,
        model: NeuralNetwork,
        loss: Loss,
        learning_rate: float = 1.2,
        num_iterations: int = 10_000,
        log_every: int = 1_000,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if num_iterations <= 0:
            raise ValueError("num_iterations must be positive.")

        self.model = model
        self.loss = loss
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.log_every = log_every

    def evaluate_accuracy(self, dataset: Dataset) -> float:
        predictions = self.model.predict(dataset.X)
        return float(np.mean(predictions == dataset.Y))

    def fit(self, dataset: Dataset, verbose: bool = True) -> TrainingHistory:
        iterations: list[int] = []
        costs: list[float] = []

        for i in range(self.num_iterations):
            Y_hat = self.model.forward(dataset.X)
            cost = self.loss.compute(Y_hat, dataset.Y)

            dA_last = self.loss.gradient(Y_hat, dataset.Y)
            self.model.backward(dA_last)
            self.model.step(self.learning_rate)

            if self.log_every > 0 and i % self.log_every == 0:
                iterations.append(i)
                costs.append(cost)
                if verbose:
                    print(f"Iteration {i:5d} | Cost: {cost:.6f}")

        accuracy = self.evaluate_accuracy(dataset)
        if verbose:
            print(f"Train accuracy: {accuracy * 100:.2f}%")

        return TrainingHistory(
            iterations=iterations,
            costs=costs,
            train_accuracy=accuracy,
        )