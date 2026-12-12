import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


def distances(query, groups, min_points=5, max_components=8):
    query = np.asarray(query, dtype=float)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        raise ValueError("Cannot calculate distances for a zero query vector")
    query = query / query_norm
    # Use one covariance metric for every class so plane and centroid distances
    # remain comparable. Center within each class to estimate within-class noise.
    arrays = []
    for label in ("support", "oppose", "neutral"):
        values = np.asarray(groups.get(label, []), dtype=float)
        if len(values):
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("Cannot calculate distances for zero evidence vectors")
            values = values / norms
        arrays.append(values)
    centered = [values - values.mean(axis=0) for values in arrays if len(values) >= 2]
    if centered:
        covariance = LedoitWolf().fit(np.concatenate(centered))
        precision = covariance.precision_
        if not np.any(precision):
            precision = np.eye(query.size)
    else:
        precision = np.eye(query.size)
    result = {}
    for label, vectors in zip(("support", "oppose", "neutral"), arrays):
        if len(vectors) == 0:
            result[label] = {"method": "no plane", "distance": None}
            continue
        center = vectors.mean(axis=0)
        delta = query - center
        if len(vectors) < min_points:
            result[label] = {"method": "centroid", "distance": float(np.sqrt(max(0, delta @ precision @ delta)))}
            continue
        # A PCA plane is two-dimensional; the configured cap may reduce it.
        count = min(2, max_components, len(vectors) - 1, vectors.shape[1])
        pca = PCA(n_components=count).fit(vectors)
        basis = pca.components_[pca.explained_variance_ > 1e-12].T
        # Minimize Mahalanobis distance over all points on the affine plane.
        coefficients = np.linalg.pinv(basis.T @ precision @ basis) @ basis.T @ precision @ delta
        residual = delta - basis @ coefficients
        distance = np.sqrt(max(0, residual @ precision @ residual))
        result[label] = {"method": "plane", "distance": float(distance)}
    return result
