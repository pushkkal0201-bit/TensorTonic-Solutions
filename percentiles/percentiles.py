import numpy as np

def percentiles(x, q):
    x = np.sort(x)
    q = np.asarray(q, dtype=float)

    n = len(x)

    r = (q / 100) * (n - 1)

    l = np.floor(r).astype(int)
    u = np.ceil(r).astype(int)

    w = r - l

    return (1 - w) * x[l] + w * x[u]