import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.array(T, dtype=float)
    points = np.array(points, dtype=float)

    R = T[:3, :3]
    t = T[:3, 3]

    return points @ R.T + t