"""Simultaneous sampled PTZ-CBF inequalities on physical control velocities."""
import numpy as np
from scipy.optimize import minimize

import config as C
from course import basis, frame, solids, stations


def envelope(r0, t):
    if t >= 1:
        return np.zeros_like(r0), np.zeros_like(r0)
    r = r0*np.exp(-C.DECAY*t/(1-t))
    return r, -C.DECAY*r/(1-t)**2


def solid_barrier(q, sizes):
    """Dimensionless smooth rescaling of sum((q/H)^6)-1 and its local gradient."""
    u = q/sizes
    # Sixth root keeps far-away constraints well scaled. Shift both sides
    # equally to preserve the zero surface and avoid a singularity at q=0.
    tiny = 1e-12
    radius = ((u**6).sum(axis=-1) + tiny)**(1/6)
    return radius - (1+tiny)**(1/6), u**5/(sizes*radius[..., None]**5)


def constraints():
    """Precompute geometry and return h (rows,) and J (rows,2*M) at any state."""
    s = stations(C.GUIDANCE)
    B, fixed = basis(s)
    centers, rotations = frame(s)
    axes = rotations[:, :, :2]  # columns N and Z at each path station
    origins, R, sizes = solids()
    # Row-vector equivalent of R.T @ (p-o), for every station and solid.
    local_center = np.einsum('ski,kij->skj', centers[:, None]-origins, R)
    local_axes = np.einsum('sid,kij->skjd', axes, R)
    gates = [*C.GATES, (1., *C.GATES[0][1:])]
    indices = np.searchsorted(s, np.round(np.array(gates)[:, 0], 14))
    # Bound rows are ordered by station, axis, then lower/upper face.
    bounds = np.vstack((np.tile(C.LIMITS, (len(s), 1)), np.array(gates)[:, 1:])) - C.BUFFER
    signs = np.array([1., -1.])
    bound_B = np.vstack((B, B[indices]))
    bound_J = np.einsum('sm,ad,b->sabmd', bound_B, np.eye(2), signs).reshape(-1, 2*C.M)

    def evaluate(controls):
        offsets = B @ controls + fixed
        q = local_center + np.einsum('skjd,sd->skj', local_axes, offsets)
        h, gradient = solid_barrier(q, sizes+C.BUFFER)
        # R @ gradient, projected onto N,Z and distributed to all nearby
        # controls by the Hermite basis. Columns alternate d0,z0,d1,z1,...
        local = np.einsum('skj,skjd->skd', gradient, local_axes)
        J = np.einsum('skd,sm->skmd', local, B).reshape(-1, 2*C.M)
        values = np.vstack((offsets, offsets[indices]))
        margins = bounds[..., None] + values[..., None]*signs
        return np.r_[h.ravel(), margins.ravel()], np.vstack((J, bound_J))

    return evaluate


def project(J, rhs, aperture_rows=0):
    """Minimize 0.5 ||change||² with J @ change >= rhs.

    Solve a growing subset, adding the worst missed row. A subset optimum
    feasible for ALL rows is also the full optimum. Infeasibility or numerical
    failure triggers a bounded soft-constraint QP. Always report the full residual.
    """
    delta = np.zeros(J.shape[1])
    residual = rhs.copy()
    active = []
    status = 'nominal'
    for _ in range(80):
        row = int(residual.argmax())
        if residual[row] <= C.TOL/10:
            return delta, status, residual
        if row in active or np.linalg.norm(J[row]) < 1e-12:
            break
        active.append(row)
        A, b = J[active], rhs[active]
        result = minimize(lambda d: .5*(d @ d), delta, jac=lambda d: d,
                          constraints=dict(type='ineq', fun=lambda d: A @ d-b, jac=lambda d: A),
                          method='SLSQP', options={'ftol': 1e-10, 'maxiter': 100})
        if not result.success:
            break
        status = 'qp'
        delta = result.x
        residual = rhs-J @ delta

    # With conflicts, minimize the change plus a penalty on every squared
    # positive residual. Eliminating nonnegative slacks gives a smooth loss.
    # This fallback is explicitly bounded and never changes the pass threshold.
    # For an initial point beyond a gate bar, the outward bar normal
    # opposes re-entry. Give opening violations extra cost so the evolving
    # curve can move back through the bar. Still count every failed row.
    cost = np.full(len(rhs), C.SLACK_COST)
    if aperture_rows:
        cost[-aperture_rows:] *= C.APERTURE_COST

    def loss(d):
        violation = np.maximum(0., rhs - J @ d)
        value = .5*(d @ d + (cost*violation) @ violation)
        return value, d - (cost*violation) @ J

    result = minimize(loss, np.zeros_like(delta), jac=True, method='L-BFGS-B',
                      bounds=[(-C.FALLBACK_LIMIT, C.FALLBACK_LIMIT)]*len(delta))
    delta = result.x if np.isfinite(result.x).all() else np.zeros_like(delta)
    return delta, 'fallback' if result.success else 'failed', rhs-J @ delta


def correct(evaluate, r0, controls, nominal, t):
    h, J = evaluate(controls)
    r, dr = envelope(r0, t)
    rhs = -C.GAMMA*(h+r)-dr-J @ nominal.ravel()
    bad = (rhs > C.TOL) & ((J*J).sum(axis=1) < 1e-24)
    delta, status, residual = project(J, rhs, 4*(len(C.GATES)+1))
    log = dict(time=float(t), status=status, residual=max(0., float(residual.max())),
               worst_row=int(residual.argmax()), unusable=int(bad.sum()),
               correction=float(np.linalg.norm(delta)))
    return nominal + delta.reshape(nominal.shape), log
