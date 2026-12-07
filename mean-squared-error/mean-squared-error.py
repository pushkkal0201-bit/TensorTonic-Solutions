import numpy as np

def mean_squared_error(y_pred, y_true):
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)

    errors = y_pred - y_true
    mse = np.mean(errors ** 2)

    return float(mse)