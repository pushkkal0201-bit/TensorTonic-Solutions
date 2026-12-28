import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    x = np.array(x, dtype=float)
    x[x < 0] *= alpha
    return x