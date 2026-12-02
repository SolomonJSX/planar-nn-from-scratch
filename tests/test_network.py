import numpy as np
from numpy.typing import NDArray

from planar_nn.core.activations import ReLU, Sigmoid, Tanh
from planar_nn.core.layers import DenseLayer
from planar_nn.core.losses import BinaryCrossEntropy
from planar_nn.core.network import NeuralNetwork
from planar_nn.data.planar import PlanarDatasetGenerator
from planar_nn.training.trainer import Trainer


def test_planar_dataset_shapes() -> None:
    ds = PlanarDatasetGenerator(n_samples=400, noise=0.2, seed=1).generate()
    assert ds.X.shape == (2, 400)
    assert ds.Y.shape == (1, 400)
    assert set(np.unique(ds.Y)) == {0.0, 1.0}


def test_dense_layer_shapes() -> None:
    rng = np.random.default_rng(42)
    layer = DenseLayer(n_in=2, n_out=5, activation=ReLU(), rng=rng)
    x = rng.standard_normal((2, 12))

    out = layer.forward(x)
    dA_prev = layer.backward(np.ones_like(out))

    assert out.shape == (5, 12)
    assert dA_prev.shape == (2, 12)
    assert layer.b.shape == (5, 1)


def test_gradient_check() -> None:
    rng = np.random.default_rng(7)
    X: NDArray[np.float64] = rng.standard_normal((2, 5))
    Y: NDArray[np.float64] = np.array([[1.0, 0.0, 1.0, 0.0, 1.0]])

    layers = [
        DenseLayer(2, 3, Tanh(), rng=rng),
        DenseLayer(3, 2, Tanh(), rng=rng),
        DenseLayer(2, 1, Sigmoid(), rng=rng),
    ]
    net = NeuralNetwork(layers)
    loss = BinaryCrossEntropy()

    # Аналитический градиент
    Y_hat = net.forward(X)
    net.backward(loss.gradient(Y_hat, Y))

    grad_analytical: list[float] = []
    grad_numerical: list[float] = []
    eps = 1e-7

    for layer in layers:
        assert layer._dW is not None and layer._db is not None
        for param, dparam in ((layer.W, layer._dW), (layer.b, layer._db)):
            for idx in np.ndindex(param.shape):
                orig = float(param[idx])

                param[idx] = orig + eps
                cost_plus = loss.compute(net.forward(X), Y)

                param[idx] = orig - eps
                cost_minus = loss.compute(net.forward(X), Y)

                param[idx] = orig

                grad_numerical.append((cost_plus - cost_minus) / (2.0 * eps))
                grad_analytical.append(float(dparam[idx]))

    num = np.array(grad_numerical)
    ana = np.array(grad_analytical)
    diff = float(np.linalg.norm(num - ana) / (np.linalg.norm(num) + np.linalg.norm(ana)))

    assert diff < 1e-7


def test_training_converges() -> None:
    ds = PlanarDatasetGenerator(n_samples=200, noise=0.2, seed=1).generate()
    rng = np.random.default_rng(1)
    net = NeuralNetwork(
        [
            DenseLayer(2, 6, Tanh(), rng=rng),
            DenseLayer(6, 4, Tanh(), rng=rng),
            DenseLayer(4, 1, Sigmoid(), rng=rng),
        ]
    )
    trainer = Trainer(
        model=net,
        loss=BinaryCrossEntropy(),
        learning_rate=1.2,
        num_iterations=2000,
        log_every=500,
    )
    history = trainer.fit(ds, verbose=False)

    assert history.costs[-1] < history.costs[0]
    assert history.train_accuracy > 0.85