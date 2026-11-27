"""Direct TwoNN maximum-likelihood intrinsic-dimension estimator.

No feature scaling, temporal exclusion, neighbor-count sweep, or CDF fit is
applied.  Exact duplicates are removed and reported.  Too few unique points,
numerically zero neighbor distances, and all-tied ratios raise ValueError rather
than returning a fabricated finite dimension.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


METHOD_VERSION = "two_nn_v1"


def two_nn(samples, return_metadata=False):
    """Return ``1 / mean(log(r_second / r_first))`` in float64.

    ``return_metadata=True`` returns a JSON-safe dict with ``estimate``, sample
    and duplicate counts, and method information instead of just the scalar.
    Self-neighbors are excluded.  Individual equal-distance ties contribute
    zero; if all log ratios vanish, the estimator is undefined and raises.
    """
    raw = np.asarray(samples)
    if np.iscomplexobj(raw):
        raise ValueError("TwoNN samples must be real-valued")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 1 or x.shape[0] < 3:
        raise ValueError("TwoNN requires at least three samples in a [N,D] matrix")
    if not np.isfinite(x).all():
        raise ValueError("TwoNN samples must be finite")
    unique = np.unique(x, axis=0)
    if len(unique) < 3:
        raise ValueError("TwoNN requires at least three distinct samples")
    neighbors = NearestNeighbors(n_neighbors=3, metric="euclidean", n_jobs=1).fit(unique)
    distances, indices = neighbors.kneighbors(unique)
    # Explicitly remove each query's own index, rather than treating zero
    # distances as duplicates and accidentally concealing numerical failures.
    nonself = indices != np.arange(len(unique))[:, None]
    if not np.all(nonself.sum(axis=1) == 2):
        raise ValueError("TwoNN could not identify self-neighbors reliably")
    radii = distances[nonself].reshape(-1, 2)
    first, second = radii[:, 0], radii[:, 1]
    if not np.isfinite(radii).all() or np.any(first <= 0) or np.any(second < first):
        raise ValueError("TwoNN neighbor distances are degenerate or nonfinite")
    log_ratios = np.log(second) - np.log(first)
    mean_log = float(np.mean(log_ratios))
    if not np.isfinite(mean_log) or mean_log <= 0:
        raise ValueError("TwoNN is undefined because neighbor distance ratios are all tied")
    estimate = float(1.0 / mean_log)
    if not np.isfinite(estimate):
        raise ValueError("TwoNN estimate is nonfinite")
    metadata = {"estimate": estimate, "schema_version": 1, "method_version": METHOD_VERSION,
                "estimator": "two_nn_mle", "metric": "euclidean",
                "dtype": "float64", "scaling": "none",
                "n_samples": len(x), "n_unique": len(unique),
                "duplicates_removed": len(x) - len(unique),
                "tied_neighbor_ratios": int(np.count_nonzero(log_ratios == 0)),
                "mean_log_neighbor_ratio": mean_log}
    return metadata if return_metadata else estimate
