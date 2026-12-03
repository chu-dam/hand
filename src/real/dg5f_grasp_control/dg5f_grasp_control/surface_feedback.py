"""Virtual-contact geometry, slope feedback and bounded regrasp X IK."""

import numpy as np

from dg5f_grasp_control.kinematics import tip_jacobian, tip_position


def virtual_contacts(points, q, center, side):
    points, q, center = (np.asarray(value, dtype=float) for value in (points, q, center))
    if (points.shape != (5, 3) or q.shape != (20,) or center.shape != (3,)
            or not np.all(np.isfinite(np.r_[points.ravel(), q, center]))):
        return None
    a, b, c, d = q[:4]
    direction = np.array([
        -np.sin(b)*np.cos(c+d),
        -np.sin(a)*np.sin(c+d)+np.cos(a)*np.cos(b)*np.cos(c+d),
        np.sin(a)*np.cos(b)*np.cos(c+d)+np.cos(a)*np.sin(c+d),
    ])
    origins = points.copy()
    origins[0] += .005*direction*(1 if side == "right" else -1)
    inward = center-origins
    distances = np.linalg.norm(inward, axis=1)
    if np.any(distances <= .009):
        return None
    return origins+.009*inward/distances[:, None]


def regrasp_j1_release_deg(contacts, center, upper_deg):
    """Use the shortest index/middle/ring contact radius; tip correction is already applied."""
    if contacts is None or center is None:
        return None
    contacts, center = np.asarray(contacts, dtype=float), np.asarray(center, dtype=float)
    if (contacts.shape != (5, 3) or center.shape != (3,)
            or not np.all(np.isfinite(np.r_[contacts.ravel(), center, upper_deg]))):
        return None
    offsets = contacts[1:4]-center
    radius = float(np.sqrt(np.min(np.einsum("ij,ij->i", offsets, offsets))))
    # 2*r = 55..75 mm maps to 8..upper_deg, with one sqrt and no diameter conversion.
    fraction = float(np.clip(100*radius-2.75, 0., 1.))
    return 8.+fraction*(upper_deg-8.)


def radius_slope(points):
    """Same circular-model slope as the UI, including its finite-slope display rule."""
    if points is None:
        return None
    points = np.asarray(points, dtype=float)
    if points.shape != (5, 3) or not np.all(np.isfinite(points)):
        return None
    local = (points-points.mean(axis=0))*1000
    x, y, z = local.T
    if np.ptp(x) < 2:
        return None
    rows = np.column_stack((np.ones(5), y, z, x))
    scales = np.linalg.norm(rows, axis=0)
    if np.any(scales < 1e-9):
        return None
    try:
        orthogonal, triangular = np.linalg.qr(rows/scales)
        if np.any(np.abs(np.diag(triangular)) < .05):
            return None
        constant, twice_y, twice_z, k = np.linalg.solve(triangular, orthogonal.T @ (y*y+z*z))/scales
    except np.linalg.LinAlgError:
        return None
    r_squared = constant+(twice_y*twice_y+twice_z*twice_z)/4
    radii_squared = np.array([r_squared, r_squared+k*x.min(), r_squared+k*x.max()])
    if not np.all(np.isfinite(radii_squared)) or np.any(radii_squared <= 0):
        return None
    slope = float(k/(2*np.sqrt(r_squared)))
    return slope if np.isfinite(slope) else None


def slope_to_offset(slope, cfg):
    if slope is None or not np.isfinite(slope) or not cfg.surface_feedback_enabled:
        return 0.
    parameters = [cfg.surface_feedback_target_slope, cfg.surface_feedback_positive_mm,
                  cfg.surface_feedback_negative_mm, cfg.surface_feedback_max_offset_m]
    if not np.all(np.isfinite(parameters)) or min(parameters[1:]) < 0:
        return 0.
    error = slope-cfg.surface_feedback_target_slope
    gain = cfg.surface_feedback_positive_mm if error > 0 else cfg.surface_feedback_negative_mm
    return float(np.clip(error*gain*.001, -cfg.surface_feedback_max_offset_m, cfg.surface_feedback_max_offset_m))


def regrasp_x_ik(q, finger, nominal, offset, lower, upper):
    """Move the release endpoint along X; keep thumb J1 and reduce unreachable offsets."""
    nominal = np.asarray(nominal, dtype=float).copy()
    q = np.asarray(q, dtype=float).copy()
    ids = np.arange(4*(finger-1), 4*finger)
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (not np.all(np.isfinite(np.r_[q, nominal, offset]))
            or np.any(nominal < lower) or np.any(nominal > upper)):
        return nominal, 0., "INVALID_TARGET"
    q[ids] = nominal
    start = tip_position(q, finger)
    moving = ids[1:] if finger == 1 else ids
    lo, hi = (lower[1:], upper[1:]) if finger == 1 else (lower, upper)

    def solve(dx):
        trial = q.copy()
        target = start+np.array([dx, 0., 0.])
        # Sub-mm requests must not be swallowed by the old 0.5 mm IK tolerance.
        tolerance = min(.00005, max(1e-8, abs(dx)*.1))
        for _ in range(30):
            error = target-tip_position(trial, finger)
            if np.linalg.norm(error) <= tolerance:
                return trial[ids].copy()
            jacobian = tip_jacobian(trial, finger)
            if finger == 1:
                jacobian = jacobian[:, 1:]
            try:
                delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T+.003**2*np.eye(3), error)
            except np.linalg.LinAlgError:
                return None
            trial[moving] = np.clip(trial[moving]+np.clip(delta, -.1, .1), lo, hi)
        return None

    adjusted = solve(offset)
    status = "FULL"
    if adjusted is None:
        low, high = 0., 1.
        for _ in range(10):
            scale = (low+high)/2
            candidate = solve(scale*offset)
            if candidate is None:
                high = scale
            else:
                low, adjusted = scale, candidate
        status = "PARTIAL"
    if adjusted is None:
        return nominal, 0., "IK_FAILED"
    q[ids] = adjusted
    return adjusted, float(tip_position(q, finger)[0]-start[0]), status
