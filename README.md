# Planar NN from Scratch (NumPy)

Глубокая L-слойная нейронная сеть с нуля на чистом Python и NumPy (без PyTorch/TensorFlow) для решения задачи бинарной классификации (**Planar Data Classification**) по методологии курса Andrew Ng (*Deep Learning Specialization, Course 1*).

Проект спроектирован с соблюдением **Clean Architecture**, принципов **SOLID**, строгой типизации (`mypy --strict`) и верифицирован численной проверкой градиентов (*Numerical Gradient Checking*).

## Архитектура проекта

```text
├── main.py                        # Composition Root: сборка модели и запуск обучения
├── src/planar_nn/
│   ├── data/planar.py             # Генератор 2D-датасета "цветок" (DatasetGenerator)
│   ├── core/
│   │   ├── activations.py         # Sigmoid, Tanh, ReLU за интерфейсом Activation
│   │   ├── losses.py              # BinaryCrossEntropy за интерфейсом Loss
│   │   ├── layers.py              # DenseLayer (forward, backward, update)
│   │   └── network.py             # L-слойная композиция NeuralNetwork
│   ├── training/trainer.py        # Цикл обучения (Trainer) и TrainingHistory
│   └── utils/visualization.py     # Графики кривой обучения и границы решений
└── tests/test_network.py          # Unit-тесты размерностей, сходимости и gradient check
```

## Результаты (архитектура `2 → 8 → 4 → 1`, `Tanh` + `Sigmoid`)

- **Train Accuracy:** `97.25%`
- **Numerical Gradient Check:** относительная $L_2$-ошибка $< 10^{-7}$

| Кривая обучения | Граница решений |
| :---: | :---: |
| ![Learning Curve](outputs/learning_curve.png) | ![Decision Boundary](outputs/decision_boundary.png) |

## Быстрый старт

Проект использует [`uv`](https://docs.astral.sh/uv/) для управления окружением и зависимостями.

```powershell
# Установка зависимостей
uv sync

# Запуск обучения и построение графиков
uv run python main.py

# Проверка типов и запуск тестов
uv run mypy src tests main.py
uv run pytest -v
```
