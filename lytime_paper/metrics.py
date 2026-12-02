"""Paper Eq. (1): sum Gaussian-KDE mutual information over coordinate pairs."""
import numpy as np
from scipy.stats import gaussian_kde


def gaussian_kde_mutual_information(states, targets, *, max_samples=2048, seed=0):
    """Plug-in entropy estimates in nats, with explicit reproducible sampling.

    Scott bandwidth and the sample cap are reproduction settings, not values
    recovered from the paper. Singular nonconstant pairs are reported as
    undefined, never repaired by adding noise or changing the estimator.
    """
    x, y = np.asarray(states, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 4
            or min(x.shape[1], y.shape[1]) < 1):
        raise ValueError('Expected aligned [N,D] matrices with at least four rows')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('MI inputs must be finite')
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 4:
        raise ValueError('max_samples must be an integer >= 4')
    indices = np.sort(np.random.default_rng(seed).choice(len(x), min(len(x), max_samples), replace=False))
    x, y = x[indices], y[indices]
    def entropy(data):
        return -float(gaussian_kde(data, bw_method='scott').logpdf(data).mean())
    # Affine normalization improves conditioning; entropy shifts cancel in MI.
    xscale, yscale = x.std(axis=0), y.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(xscale > 0, xscale, 1)
    y = (y - y.mean(axis=0)) / np.where(yscale > 0, yscale, 1)
    hx = [entropy(x[:,i]) if xscale[i] > 0 else None for i in range(x.shape[1])]
    hy = [entropy(y[:,j]) if yscale[j] > 0 else None for j in range(y.shape[1])]
    pairs, undefined = [], []
    for i in range(x.shape[1]):
        row=[]
        for j in range(y.shape[1]):
            if hx[i] is None or hy[j] is None:
                row.append(0.)  # A deterministic constant carries no information.
                continue
            try:
                value=hx[i]+hy[j]-entropy(np.stack([x[:,i],y[:,j]]))
                if not np.isfinite(value):
                    raise ValueError('nonfinite entropy estimate')
                row.append(value)
            except (np.linalg.LinAlgError, ValueError) as error:
                row.append(None)
                undefined.append(dict(state=i,target=j,reason=str(error)))
        pairs.append(row)
    return dict(estimate=None if undefined else float(np.sum(pairs)), pairwise=pairs,
        estimator='gaussian_kde_plugin_entropy', bandwidth='scott', units='nats',
        aggregation='sum_over_state_target_pairs', negative_estimates_clipped=False,
        samples_used=len(indices), sample_cap=max_samples, sampling_seed=seed,
        undefined_pairs=undefined)
