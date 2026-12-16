def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:

    top_k = set(recommended[:k])
    relevant = set(relevant)

    hits = len(top_k & relevant)

    precision = hits / k
    recall = hits / len(relevant)

    return [precision, recall]