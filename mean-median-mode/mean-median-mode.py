
from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    # Mean
    mean = float(np.mean(x))

    # Median
    median = float(np.median(x))

    # Mode
    freq = Counter(x)
    max_freq = max(freq.values())

    mode = float(min(
        num for num, count in freq.items()
        if count == max_freq
    ))

    return {
        "mean": mean,
        "median": median,
        "mode": mode
    }
