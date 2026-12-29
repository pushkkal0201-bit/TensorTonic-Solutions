import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:

    n = len(policy_logits)

    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    logits = policy_logits.astype(np.float64)

    legal_logits = logits[legal_mask]

    m = np.max(legal_logits)

    exp = np.exp(legal_logits - m)

    P[legal_mask] = exp / np.sum(exp)

    return {"N": N, "W": W, "Q": Q, "P": P}