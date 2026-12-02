from pathlib import Path

import numpy as np

from planar_nn.core.activations import Sigmoid, Tanh
from planar_nn.core.layers import DenseLayer
from planar_nn.core.losses import BinaryCrossEntropy
from planar_nn.core.network import NeuralNetwork
from planar_nn.data.planar import PlanarDatasetGenerator
from planar_nn.training.trainer import Trainer
from planar_nn.utils.visualization import (
    plot_decision_boundary,
    plot_learning_curve,
)


def main() -> None:
    dataset = PlanarDatasetGenerator(n_samples=400, noise=0.2, seed=1).generate()
    rng = np.random.default_rng(seed=1)

    model = NeuralNetwork(
        layers=[
            DenseLayer(n_in=2, n_out=8, activation=Tanh(), rng=rng),
            DenseLayer(n_in=8, n_out=4, activation=Tanh(), rng=rng),
            DenseLayer(n_in=4, n_out=1, activation=Sigmoid(), rng=rng),
        ]
    )

    trainer = Trainer(
        model=model,
        loss=BinaryCrossEntropy(),
        learning_rate=1.2,
        num_iterations=5_000,
        log_every=1_000,
    )
    history = trainer.fit(dataset, verbose=True)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plot_learning_curve(
        history=history,
        save_path=output_dir / "learning_curve.png",
        show=True,
    )
    plot_decision_boundary(
        predict_fn=model.predict,
        dataset=dataset,
        title=f"L-Layer NN Decision Boundary (Acc: {history.train_accuracy * 100:.2f}%)",
        save_path=output_dir / "decision_boundary.png",
        show=True,
    )


if __name__ == "__main__":
    main()