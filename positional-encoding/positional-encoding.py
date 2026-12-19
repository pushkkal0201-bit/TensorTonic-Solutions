import numpy as np

def positional_encoding(seq_len: int, d_model: int,
                        base: float = 10000.0) -> np.ndarray:

    pos = np.arange(seq_len).reshape(-1, 1)

    i = np.arange(0, d_model, 2)

    divisor = base ** (i / d_model)

    angles = pos / divisor

    pe = np.zeros((seq_len, d_model), dtype=float)

    pe[:, 0::2] = np.sin(angles)

    pe[:, 1::2] = np.cos(angles[:, :d_model // 2])

    return pe