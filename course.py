"""Course geometry. Phase s is dimensionless, positions are in metres."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline
import config as C


def midpoints():
    return (np.arange(C.M) + .5) / C.M


def frame(s):
    """Return center (...,3) and rotation (...,3,3) with columns N,Z,T."""
    a = 2 * np.pi * np.asarray(s)
    x, y = C.RADII
    center = np.stack((x*np.cos(a), y*np.sin(a), C.ALTITUDE+C.RISE*np.sin(2*a)), -1)
    normal = np.stack((y*np.cos(a), x*np.sin(a), np.zeros_like(a)), -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    up = np.broadcast_to([0., 0., 1.], normal.shape)
    return center, np.stack((normal, up, np.cross(up, normal)), -1)


def xyz(s, offsets):
    center, rotation = frame(s)
    return center + np.einsum('...ij,...j->...i', rotation[..., :2], offsets)


def solids():
    """Each row defines one sixth-power solid, including the four bars per gate."""
    rows = list(C.OBSTACLES)
    for s, w, h in C.GATES:
        for sign in (-1, 1):
            rows.append((s, sign*(w+C.BAR), 0, C.BAR, h+2*C.BAR, C.DEPTH))
            rows.append((s, 0, sign*(h+C.BAR), w+2*C.BAR, C.BAR, C.DEPTH))
    rows = np.array(rows)
    return xyz(rows[:, 0], rows[:, 1:3]), frame(rows[:, 0])[1], rows[:, 3:]


def stations(n):
    critical = [row[0] for row in (*C.GATES, *C.OBSTACLES)]
    edges = np.linspace(0, 1, len(C.SECTORS)+1)
    # Merge floating-point duplicates before computing adjacent segment angles.
    return np.unique(np.round(np.r_[np.linspace(0, 1, n), midpoints(), edges, critical], 14))


def _interpolate(values):
    """One shared derivative per knot. Endpoint offset slopes are zero."""
    knots = np.r_[0., midpoints(), 1.]
    slopes = np.gradient(values, knots, axis=0)  # half-intervals at the ends
    slopes[[0, -1]] = 0
    return CubicHermiteSpline(knots, values, slopes)


def lap_spline(controls):
    return _interpolate(np.vstack((C.ENDS[0], controls, C.ENDS[1])))


def basis(s):
    """Apply the same linear slope rule to unit vectors, including their neighbors."""
    full = _interpolate(np.eye(C.M+2))(s)
    # Offsets at stations are B @ controls + fixed. Endpoints never evolve.
    return full[:, 1:-1], full[:, [0, -1]] @ C.ENDS
