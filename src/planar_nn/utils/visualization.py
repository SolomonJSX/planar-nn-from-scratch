from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from planar_nn.data.planar import Dataset
from planar_nn.training.trainer import TrainingHistory


def plot_decision_boundary(
    predict_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    dataset: Dataset,
    title: str = "Decision Boundary",
    step: float = 0.02,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """Строит границу решений модели на 2D-плоскости."""
    x_min = float(dataset.X[0, :].min()) - 1.0
    x_max = float(dataset.X[0, :].max()) + 1.0
    y_min = float(dataset.X[1, :].min()) - 1.0
    y_max = float(dataset.X[1, :].max()) + 1.0

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, step),
        np.arange(y_min, y_max, step),
    )

    # Переводим сетку в формат (2, H * W)
    grid = np.c_[xx.ravel(), yy.ravel()].T.astype(np.float64)
    Z = predict_fn(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.8)  
    ax.scatter(
        dataset.X[0, :],
        dataset.X[1, :],
        c=dataset.Y.ravel(),
        cmap=plt.cm.Spectral, 
        edgecolors="k",
        linewidths=0.5,
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_learning_curve(
    history: TrainingHistory,
    title: str = "Learning Curve",
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """Строит график изменения функции стоимости по итерациям."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.iterations, history.costs, marker="o", linewidth=2)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Cost (Binary Cross-Entropy)")
    ax.set_title(f"{title} (Train Accuracy: {history.train_accuracy * 100:.2f}%)")
    ax.grid(True, linestyle="--", alpha=0.6)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)