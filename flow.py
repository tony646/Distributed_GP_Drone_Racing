"""Local training, latent GP predictions and fusion in standardized coordinates."""
import string
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist

import config as C
from course import midpoints, xyz

LETTERS = string.ascii_uppercase[:len(C.PREFERENCES)]


def support(s):
    # Phase wraps for availability only. Physical endpoint offsets stay distinct.
    groups = np.array([[name in group for name in LETTERS] for group in C.SECTORS])
    return groups[(np.asarray(s) % 1 * len(groups)).astype(int)]


def demonstrations():
    """Keep (expert, trajectory, sample, coordinate) until forming GP pairs."""
    if sorted(''.join(C.SECTORS)) != list(LETTERS) or C.M % len(C.SECTORS):
        raise ValueError("Assign each expert once and give each sector equal control count")
    streams = np.random.SeedSequence(C.TRAIN_SEED).spawn(len(LETTERS))
    plot_rng = np.random.default_rng(C.PLOT_SEED)
    ids = np.arange(len(LETTERS)*C.TRAJECTORIES).reshape(len(LETTERS), -1)
    records = []
    for i, name in enumerate(LETTERS):
        sector = next(j for j, group in enumerate(C.SECTORS) if name in group)
        limits = np.array([sector, sector+1]) / len(C.SECTORS)
        s = np.linspace(*limits, C.KNOTS)
        wave = np.column_stack((np.sin(4*np.pi*s+i), np.cos(6*np.pi*s+i)))
        demo_seed, pair_seed = streams[i].spawn(2)
        rng = np.random.default_rng(demo_seed)
        shared = rng.normal(0, C.SHARED_SD, (C.TRAJECTORIES, 1, 2))
        noise = rng.normal(0, C.KNOT_SD, (C.TRAJECTORIES, len(s), 2))
        knots = C.PREFERENCES[i] + C.WAVE*wave + shared + noise
        slopes = np.gradient(knots, s, axis=1)
        spline = CubicHermiteSpline(s, knots, slopes, axis=1)
        phases = midpoints()[support(midpoints())[:, i]]
        dense = np.linspace(*limits, C.DEMO_DISPLAY)
        selected = plot_rng.choice(ids[i], min(C.PLOT_COUNT, C.TRAJECTORIES), replace=False)
        records.append(dict(knot_s=s, knots=knots, slopes=slopes, phases=phases,
                            controls=spline(phases), curves=xyz(dense, spline(dense)),
                            trajectory_ids=ids[i], plot_ids=selected, ranges=limits,
                            pair_seed=pair_seed.generate_state(4)))
    return {key: np.stack([r[key] for r in records]) for key in records[0]}


def normalization(controls):
    axes = tuple(range(controls.ndim-1))
    scale = controls.std(axis=axes)
    return controls.mean(axis=axes), np.where(scale > 1e-12, scale, 1.)


def features(x, s, t):
    a = 2*np.pi*s
    return np.column_stack((x, np.sin(a), np.cos(a), np.broadcast_to(t, len(x))))


def pairs(data, i, mean, scale):
    # Flatten in trajectory-major order. Repeat the ordered phases for each ID.
    target = data['controls'][i].reshape(-1, 2)
    x1 = (target - mean) / scale
    rng = np.random.default_rng(data['pair_seed'][i])
    x0 = rng.standard_normal(x1.shape)
    t = rng.random(len(x1))
    xt = x0 + t[:, None]*(x1-x0)
    inputs = features(xt, np.tile(data['phases'][i], C.TRAJECTORIES), t)
    n = C.TRAJECTORIES * C.M // len(C.SECTORS)
    assert inputs.shape == (n, 5) and x1.shape == (n, 2)
    return inputs, x1-x0


def kernel(x, y):
    scales = np.array(C.ARD)
    if C.STATIONARY:
        return C.SIGNAL*np.exp(-.5*cdist(x/scales, y/scales, 'sqeuclidean'))
    # Only the two standardized offsets modulate the four spatial scales.
    lx = 1 + C.STRENGTH*np.tanh(x[:, :2].mean(axis=1))[:, None]
    ly = 1 + C.STRENGTH*np.tanh(y[:, :2].mean(axis=1))
    L = lx**2 + ly**2
    distance = cdist(x[:, :4]/scales[:4], y[:, :4]/scales[:4], 'sqeuclidean')
    dt = (x[:, 4:5]-y[:, 4])/scales[4]
    return C.SIGNAL*(2*lx*ly/L)**2 * np.exp(-distance/L - .5*dt**2)


def fit(inputs, velocities):
    covariance = kernel(inputs, inputs)
    covariance.flat[::len(inputs)+1] += C.NOISE + C.JITTER
    factor = cho_factor(covariance, lower=True)
    return inputs, factor[0], cho_solve(factor, velocities)


def predict(model, query):
    inputs, lower, alpha = model
    cross = kernel(query, inputs)
    mu = cross @ alpha
    # diag(k K^-1 k.T) is the column sum of squares after one triangular solve.
    solved = solve_triangular(lower, cross.T, lower=True, check_finite=False)
    variance = C.SIGNAL - (solved**2).sum(axis=0)
    if variance.min() < -1e-8 or not (np.isfinite(variance).all() and np.isfinite(mu).all()):
        raise FloatingPointError("Invalid GP posterior")
    return mu, np.maximum(variance, 0.)


def combine(means, variances, mask, phases, prior=C.SIGNAL):
    """Normalize information gain and then precision within each control row."""
    count = mask.sum(axis=1, keepdims=True)
    if not count.all():
        raise ValueError(f"No training sector support at phase {phases[(count == 0).ravel()]}")
    # Missing entries have no information. Never multiply their NaNs by zero.
    v = np.where(mask, np.maximum(variances, C.FLOOR), 1.)
    gain = np.where(mask, np.maximum(0., .5*np.log(prior/v)), 0.)
    total = gain.sum(axis=1, keepdims=True)
    beta = np.divide(gain, total, out=mask/count, where=total > 1e-12)
    precision = beta/v
    weights = precision/precision.sum(axis=1, keepdims=True)
    if (not np.isfinite(weights).all() or (weights < 0).any() or weights[~mask].any()
            or np.max(abs(weights.sum(axis=1)-1)) > 1e-10):
        raise FloatingPointError("Invalid local weights")
    fused = (weights[..., None]*np.where(mask[..., None], means, 0.)).sum(axis=1)
    return fused, weights


def fuse(models, x, t):
    phases = midpoints()
    mask = support(phases)
    query = features(x, phases, t)
    means = np.full((*mask.shape, 2), np.nan)
    variances = np.full(mask.shape, np.nan)
    for i, model in enumerate(models):
        rows = mask[:, i]
        if rows.any():
            means[rows, i], variances[rows, i] = predict(model, query[rows])
    velocity, weights = combine(means, variances, mask, phases)
    return velocity, weights, variances, mask, means
