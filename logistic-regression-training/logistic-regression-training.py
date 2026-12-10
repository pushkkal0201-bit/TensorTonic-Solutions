
import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(
        z >= 0,
        1 / (1 + np.exp(-z)),
        np.exp(z) / (1 + np.exp(z))
    )


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 1000
) -> tuple[np.ndarray, float]:

    # Number of samples and features
    N, D = X.shape

    # Initialize weights and bias
    w = np.zeros(D)
    b = 0.0

    # Perform gradient descent
    for _ in range(steps):

        # 1. Forward propagation
        z = X @ w + b
        p = _sigmoid(z)

        # 2. Calculate gradients
        error = p - y

        dw = (X.T @ error) / N
        db = np.sum(error) / N

        # 3. Update parameters
        w -= lr * dw
        b -= lr * db

    # Return trained parameters
    return w, float(b)
