
import numpy as np

def auc(fpr: list, tpr: list) -> float:
    fpr = np.array(fpr)
    tpr = np.array(tpr)

    width = np.diff(fpr)
    height = (tpr[:-1] + tpr[1:]) / 2

    return float(np.sum(width * height))
