"""Dense sampled geometry and separate FM solver diagnostics."""
import numpy as np
from scipy.optimize import linprog

import config as C
from course import frame, xyz, stations, solids, lap_spline
from guidance import constraints
from flow import LETTERS


def gate_checks(s, path):
    """Check ordered, forward plane crossings, including one-sided endpoints."""
    events = []
    for phase, w, h in (*C.GATES, (1., *C.GATES[0][1:])):
        center, rotation = frame(phase)
        i = np.searchsorted(s, round(phase, 14))
        q = (path[max(i-1, 0):i+2]-center) @ rotation
        point = q[int(i > 0)]
        forward = abs(point[2]) < 1e-10 and np.all(np.diff(q[:, 2]) > 0)
        inside = np.all(abs(point[:2]) < [w, h])
        events.append(dict(phase=phase, forward=bool(forward), inside=bool(inside),
                           offsets_m=point[:2].tolist()))
    return events


def solid_checks(path):
    origins, rotations, sizes = solids()
    local = np.einsum('ski,kij->skj', path[:, None]-origins, rotations)
    power = ((local/sizes)**6).sum(axis=-1)
    h = power-1
    # rho is dimensionless. This conservative metre bound is zero inside.
    lower = np.maximum(0, power**(1/6)-1)*sizes.min(axis=1)
    return dict(min_h=float(h.min()), clearance_lower_m=float(lower.min()),
                penetrating_rows=np.where(h.min(axis=0) < 0)[0].tolist(),
                penetration_samples=int((h.min(axis=1) < 0).sum()))


def join_errors(spline):
    # Evaluate each cubic's left and right limits analytically at interior knots.
    a, b, c, d = spline.c
    step = np.diff(spline.x)[:, None]
    right = ((a*step+b)*step+c)*step+d
    slope = (3*a*step+2*b)*step+c
    return float(abs(right[:-1]-d[1:]).max()), float(abs(slope[:-1]-c[1:]).max())


def geometry(controls):
    spline = lap_spline(controls)
    s = stations(C.VALIDATION)
    offsets = spline(s)
    path = xyz(s, offsets)
    report = solid_checks(path)
    endpoints = xyz(np.array([0., 1.]), C.ENDS)
    errors = np.linalg.norm(path[[0,-1]]-endpoints, axis=1)
    excursion = np.maximum(0, abs(offsets)-C.LIMITS).max(axis=0)
    position_jump, slope_jump = join_errors(spline)
    gates = gate_checks(s, path)

    segments = np.diff(path, axis=0)
    length = np.linalg.norm(segments, axis=1)
    unit = segments/length[:, None]
    angles = np.arctan2(np.linalg.norm(np.cross(unit[:-1], unit[1:]), axis=1),
                        (unit[:-1]*unit[1:]).sum(axis=1))
    curvature = 2*angles/(length[:-1]+length[1:])
    # Compare one control interval centered on each sector edge to the lap.
    edges = np.linspace(0, 1, len(C.SECTORS)+1)[1:-1]
    near = np.any(abs(s[1:-1, None]-edges) <= .5/C.M, axis=1)
    finite = bool(np.isfinite(path).all() and np.isfinite(curvature).all())
    passed = (finite and errors.max() < 1e-10 and excursion.max() <= 1e-10
              and max(position_jump, slope_jump) < 1e-10 and report['min_h'] >= 0
              and all(g['inside'] and g['forward'] for g in gates))
    report.update(geometry_pass=bool(passed), stations=len(s), finite=finite,
                  endpoint_errors_m=errors.tolist(), corridor_excursion_m=excursion.tolist(),
                  gates=gates, position_jump_m=position_jump, slope_jump_m_per_phase=slope_jump,
                  max_turn_deg=float(np.degrees(angles.max())),
                  max_boundary_turn_deg=float(np.degrees(angles[near].max())),
                  max_curvature_per_m=float(curvature.max()),
                  boundary_curvature_per_m=float(curvature[near].max()),
                  boundary_above_lap_p99=bool(curvature[near].max() > np.percentile(curvature, 99)))
    return report


def initial_conflict(controls):
    """Independent infeasibility check at t=0, without any velocity bounds.

    Minimize common slack u over all v with Jv + u >= rhs. Positive optimum
    certifies that even an arbitrarily large correction cannot satisfy all rows.
    """
    h, J = constraints()(controls)
    r0 = np.maximum(-h, 0.)
    rhs = C.DECAY*r0-C.GAMMA*(h+r0)
    result = linprog(np.r_[np.zeros(J.shape[1]), 1.], A_ub=np.c_[-J, -np.ones(len(h))],
                     b_ub=-rhs, bounds=[(None, None)]*J.shape[1]+[(0, None)])
    if not result.success:
        return dict(status=result.message)
    rows = np.flatnonzero(result.ineqlin.marginals < -1e-8)
    # Nonzero dual multipliers locate the conflicting demands. Solid rows
    # precede the four signed bounds per station, then the aperture bounds.
    grid = stations(C.GUIDANCE)
    n = len(solids()[0])
    conflicts = []
    for row in rows.tolist():
        if row < len(grid)*n:
            station, solid = divmod(row, n)
            phase, name = grid[station], f'solid {solid}'
        else:
            station, face = divmod(row-len(grid)*n, 4)
            if station < len(grid):
                phase, name = grid[station], 'corridor'
            else:
                phases = [gate[0] for gate in C.GATES] + [1.]
                phase, name = phases[station-len(grid)], 'aperture'
            name += (' lower d', ' upper d', ' lower z', ' upper z')[face]
        conflicts.append(dict(row=row, phase=float(phase), constraint=name,
                              multiplier=float(-result.ineqlin.marginals[row])))
    return dict(minimum_slack=float(result.fun), binding_rows=conflicts)


def metrics(run):
    report = geometry(run['final_controls'])
    weights = run['weights']
    sectors = np.split(run['avg_weights'], len(C.SECTORS))
    report.update(max_sum_error=float(abs(weights.sum(axis=2)-1).max()),
                  max_unsupported=float(abs(weights[:, ~run['mask']]).max(initial=0)),
                  sector_weights=[dict(zip(LETTERS, values.mean(axis=0).tolist()))
                                  for values in sectors])
    if 'solver_status' in run:
        status, counts = np.unique(run['solver_status'], return_counts=True)
        residual = run['solver_residual']
        failed = (residual > C.TOL) | (run['solver_status'] == 'failed') | (run['solver_unusable'] > 0)
        report.update(guidance_pass=not failed.any(), solver_counts=dict(zip(status.tolist(), counts.tolist())),
                      max_residual=float(residual.max()), unresolved=int(failed.sum()),
                      unresolved_times=run['solver_time'][failed].tolist(),
                      unusable_gradients=int(run['solver_unusable'].sum()),
                      mean_correction=float(run['solver_correction'].mean()),
                      max_correction=float(run['solver_correction'].max()))
    return report
