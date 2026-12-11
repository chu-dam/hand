"""5F ellipse fitting, lower-contact rotation frames and thumb-pair UV angles."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

FINGERTIP_RADIUS_M = 0.009


def allocate_rotation_wrench(points, center, axis, moment, hold_force, force_limit, *, weights=None):
    """Minimum-norm rotation/hold forces, limited together to preserve the wrench."""
    points = np.asarray(points, dtype=float)
    center, axis, hold_force = (np.asarray(x, dtype=float) for x in (center, axis, hold_force))
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or any(x.shape != (3,) for x in (center, axis, hold_force))
            or not all(np.all(np.isfinite(x)) for x in (points, center, axis, hold_force))
            or not np.all(np.isfinite([moment, force_limit])) or force_limit <= 0
            or np.linalg.norm(axis) <= 1e-12):
        return None
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (len(points),) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        return None
    axis = axis / np.linalg.norm(axis)
    mean = np.average(points,axis=0,weights=weights)
    radii = points - mean
    inertia = sum(w*(np.dot(r, r)*np.eye(3)-np.outer(r,r)) for w,r in zip(weights,radii))
    moments = np.column_stack((moment * axis, -np.cross(mean - center, hold_force)))
    spin = np.linalg.lstsq(inertia, moments, rcond=1e-6)[0]
    if np.allclose(inertia @ spin, moments, atol=1e-9, rtol=1e-5):
        rotation = weights[:,None]*np.cross(spin[:, 0], radii)
        hold = weights[:,None]*(hold_force/weights.sum()+np.cross(spin[:, 1], radii))
    else:
        # Two contacts cannot control all torque axes: preserve net force and commanded-axis moment.
        tangents = np.cross(axis, radii)
        leverage = np.sum(weights[:,None]*tangents**2)
        if leverage <= 1e-12:
            return None
        rotation = weights[:,None]*moment/leverage*tangents
        hold_moment = np.dot(np.cross(mean - center, hold_force), axis)
        hold = weights[:,None]*(hold_force/weights.sum()-hold_moment/leverage*tangents)
    peak = np.max(np.linalg.norm(rotation + hold, axis=1))
    scale = min(1., force_limit / max(peak, 1e-12))
    return rotation * scale, hold * scale


def allocate_damped_rotation_wrench(points, velocities, center, axis, drive_moment, damping_moment, hold_force, force_limit):
    """Keep braking separate from drive confidence and reject positive-power damping."""
    velocities = np.asarray(velocities, dtype=float)
    points = np.asarray(points, dtype=float)
    if velocities.shape != points.shape or not np.all(np.isfinite(velocities)):
        return None
    braking = allocate_rotation_wrench(points, center, axis, damping_moment, np.zeros(3), force_limit)
    if braking is None:
        return None
    # A delayed rate or deformed cloud must not turn the D term into an energy source.
    if float(np.sum(braking[0]*velocities)) > 1e-12:
        damping_moment = 0.
    return allocate_rotation_wrench(points, center, axis, drive_moment+damping_moment, hold_force, force_limit)


def prioritize_hold_forces(base, hold, rotation, jacobians, torque_limits, force_limit):
    """Preserve baseline grasp, fit hold first, then fit rotation into remaining limits."""
    base, hold, rotation, jacobians, torque_limits = (
        np.asarray(v, dtype=float) for v in (base, hold, rotation, jacobians, torque_limits))
    n = len(base)
    if (n == 0 or base.shape != (n, 3) or hold.shape != base.shape or rotation.shape != base.shape
            or jacobians.shape != (n, 3, 4) or torque_limits.shape != (n, 4)
            or not all(np.all(np.isfinite(v)) for v in (base, hold, rotation, jacobians, torque_limits))
            or np.any(torque_limits <= 0) or not np.isfinite(force_limit) or force_limit <= 0):
        return None
    base_tau = np.einsum("nij,ni->nj", jacobians, base)
    if np.any(np.abs(base_tau) > torque_limits+1e-9):
        # Already-saturated grasp is left unchanged; manipulation has no reliable torque budget.
        return np.zeros_like(rotation), np.zeros_like(hold), 0., 0.

    def scale(current_force, delta_force, current_tau):
        amount = 1.
        delta_tau = np.einsum("nij,ni->nj", jacobians, delta_force)
        for c, d, bound in zip(current_tau.ravel(), delta_tau.ravel(), torque_limits.ravel()):
            if abs(d) > 1e-12:
                amount = min(amount, (bound-c)/d if d > 0 else (-bound-c)/d)
        for c, d in zip(current_force, delta_force):
            a = float(d @ d)
            if a > 1e-18:
                b = float(2*c @ d)
                constant = float(c @ c-force_limit**2)
                amount = min(amount, (-b+np.sqrt(max(0., b*b-4*a*constant)))/(2*a))
        return float(np.clip(amount, 0., 1.))

    hold_scale = scale(np.zeros_like(hold), hold, base_tau)
    hold = hold*hold_scale
    rotation_scale = scale(hold, rotation, base_tau+np.einsum("nij,ni->nj", jacobians, hold))
    return rotation*rotation_scale, hold, rotation_scale, hold_scale


@dataclass
class RotationFrame:
    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray


def grasp_rotation_frame(points, center, normal_hint):
    """Use the FK grasp plane for 3..5F; 2F needs the configured palm normal."""
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)
    normal = np.asarray(normal_hint, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 5
            or center.shape != (3,) or normal.shape != (3,)
            or not all(np.all(np.isfinite(x)) for x in (points, center, normal))):
        return None
    if len(points) == 2:
        length = np.linalg.norm(normal)
        if length <= 1e-12:
            return None
        normal = normal / length
        u = points[1] - points[0]
        u -= np.dot(u, normal) * normal
        if np.linalg.norm(u) <= 1e-12:
            return None
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
    else:
        _, spread, basis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        if spread[1] <= 1e-6:
            return None
        u, v = basis[:2].copy()
        normal = np.cross(u, v)
    component = normal[0] if abs(normal[0]) > 1e-6 else normal[np.argmax(abs(normal))]
    if component < 0:
        v, normal = -v, -normal
    return RotationFrame(center.copy(), u, v, normal)


@dataclass
class EllipseSection:
    center: np.ndarray
    major: float
    minor: float
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray
    rms: float

    @property
    def orientation_valid(self):
        return (self.major ** 2 - self.minor ** 2) / (self.major ** 2 + self.minor ** 2) > 0.05


def fit_ellipse_section(points, plane=None):
    points = np.asarray(points, dtype=float)
    if points.shape != (5, 3) or not np.all(np.isfinite(points)):
        return None
    origin = points.mean(axis=0)
    centered = points - origin
    if plane is None:
        _, spread, basis = np.linalg.svd(centered, full_matrices=False)
        if spread[1] <= 1e-6:
            return None
        u, v = basis[:2].copy()
        normal = np.cross(u, v)
        # Positive follows right-hand rotation about the normal facing hand +X.
        sign_component = normal[0] if abs(normal[0]) > 1e-6 else normal[np.argmax(abs(normal))]
        if sign_component < 0:
            v = -v
    else:
        u, v = plane.u, plane.v
    projected = np.column_stack((centered @ u, centered @ v))
    covariance = projected.T @ projected / 5
    values, vectors = np.linalg.eigh(covariance)
    if values[0] <= 1e-12:
        return None
    initial_axes = np.sqrt(2 * values[::-1])
    scale = initial_axes[0]
    radius = FINGERTIP_RADIUS_M / scale
    if initial_axes[1] <= FINGERTIP_RADIUS_M + 1e-6:
        return None
    initial_direction = vectors[:, 1]
    angle = np.arctan2(initial_direction[1], initial_direction[0])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    samples = projected / scale
    axes = (initial_axes - FINGERTIP_RADIUS_M) / scale
    local = samples @ rotation
    phases = np.arctan2(local[:, 1] / axes[1], local[:, 0] / axes[0])
    initial = np.r_[0., 0., np.log(axes), angle, phases]

    def geometry(p):
        a, b = np.exp(p[2:4])
        ct, st = np.cos(p[5:]), np.sin(p[5:])
        normals = np.column_stack((ct / a, st / b))
        lengths = np.linalg.norm(normals, axis=1)[:, None]
        normals /= lengths
        surface = np.column_stack((a * ct, b * st)) + radius * normals
        c, s = np.cos(p[4]), np.sin(p[4])
        rotation = np.array([[c, -s], [s, c]])
        return a, b, ct, st, normals, lengths, surface, rotation

    def residual(p):
        *_, surface, rotation = geometry(p)
        return (surface @ rotation.T + p[:2] - samples).ravel()

    def jacobian(p):
        a, b, ct, st, normals, lengths, surface, rotation = geometry(p)
        jac = np.zeros((5, 2, 10))
        jac[:, :, :2] = np.eye(2)
        jac[:, :, 4] = surface @ np.array([[0., 1.], [-1., 0.]]) @ rotation.T
        for column, derivative, tangent in (
            (2, np.column_stack((-ct / a, np.zeros(5))), np.column_stack((a * ct, np.zeros(5)))),
            (3, np.column_stack((np.zeros(5), -st / b)), np.column_stack((np.zeros(5), b * st))),
            (5, np.column_stack((-st / a, ct / b)), np.column_stack((-a * st, b * ct))),
        ):
            normal_derivative = (derivative - normals * np.sum(normals * derivative, axis=1)[:, None]) / lengths
            values = (tangent + radius * normal_derivative) @ rotation.T
            if column == 5:
                jac[np.arange(5), :, 5 + np.arange(5)] = values
            else:
                jac[:, :, column] = values
        return jac.reshape(10, 10)

    lower = np.r_[-2., -2., np.repeat(np.log(0.0001 / scale), 2), np.repeat(-np.inf, 6)]
    upper = np.r_[2., 2., np.repeat(np.log(3.), 2), np.repeat(np.inf, 6)]
    if np.any(initial <= lower) or np.any(initial >= upper):
        return None
    try:
        fit = least_squares(residual, initial, jac=jacobian, bounds=(lower, upper), max_nfev=80,
                            ftol=1e-8, xtol=1e-8, gtol=1e-8)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None
    rms = np.linalg.norm(fit.fun) * scale / np.sqrt(5)
    if not fit.success or not np.isfinite(rms) or rms > 0.001:
        return None
    p = fit.x
    a, b = np.exp(p[2:4]) * scale
    angle = p[4] + (np.pi / 2 if b > a else 0)
    c, s = np.cos(angle), np.sin(angle)
    return EllipseSection(origin + scale * (p[0] * u + p[1] * v),
                          max(a, b), min(a, b), c * u + s * v,
                          -s * u + c * v, np.cross(u, v), float(rms))


def estimate_thumb_pair_rotation(start_points, current_points, initial, finger_ids=(1, 2, 3, 4, 5)):
    """Signed thumb->middle UV angle; use thumb->index if middle is not active."""
    start = np.asarray(start_points, dtype=float)
    present = np.asarray(current_points, dtype=float)
    ids = list(finger_ids)
    partner = 3 if 3 in ids else 2
    if (len(ids) != len(set(ids)) or 1 not in ids or partner not in ids
            or start.shape != (len(ids), 3) or present.shape != (len(ids), 3)
            or not np.all(np.isfinite(start)) or not np.all(np.isfinite(present))):
        return None
    thumb, other = ids.index(1), ids.index(partner)
    basis = np.column_stack((initial.u, initial.v))
    before = (start[other] - start[thumb]) @ basis
    after = (present[other] - present[thumb]) @ basis
    lengths = np.linalg.norm(before), np.linalg.norm(after)
    if min(lengths) <= 1e-12:
        return None
    # Normalize independently: changes in fingertip separation do not reject the estimate.
    before /= lengths[0]
    after /= lengths[1]
    sine = float(before[0] * after[1] - before[1] * after[0])
    cosine = float(np.dot(before, after))
    return float(np.arctan2(sine, cosine))


def estimate_planar_cloud_rotation(start_points, current_points, frame):
    """Equal-weight 5F planar registration; return angle and centered 3-D RMS in meters."""
    start, current = (np.asarray(p, dtype=float) for p in (start_points, current_points))
    if (start.shape != (5, 3) or current.shape != (5, 3)
            or not np.all(np.isfinite([start, current]))):
        return None
    basis = np.column_stack((frame.u, frame.v))
    a, b = start-start.mean(axis=0), current-current.mean(axis=0)
    auv, buv = a @ basis, b @ basis
    sine = float(np.sum(auv[:, 0]*buv[:, 1]-auv[:, 1]*buv[:, 0]))
    cosine = float(np.sum(auv*buv))
    if np.hypot(sine, cosine) <= 1e-12:
        return None
    angle = float(np.arctan2(sine, cosine))
    n = frame.normal
    predicted = (a*np.cos(angle)+np.cross(n, a)*np.sin(angle)
                 + np.outer(a @ n, n)*(1.-np.cos(angle)))
    rms = float(np.sqrt(np.mean(np.sum((b-predicted)**2, axis=1))))
    return angle, rms


def planar_cloud_angular_velocity(points, velocities, frame):
    """Least-squares angular rate from FK velocities, with translation removed."""
    points, velocities = (np.asarray(p, dtype=float) for p in (points, velocities))
    if (points.shape != (5, 3) or velocities.shape != (5, 3)
            or not np.all(np.isfinite([points, velocities]))):
        return None
    basis = np.column_stack((frame.u, frame.v))
    p = (points-points.mean(axis=0)) @ basis
    v = (velocities-velocities.mean(axis=0)) @ basis
    spread = float(np.sum(p*p))
    if spread <= 1e-12:
        return None
    return float(np.sum(p[:, 0]*v[:, 1]-p[:, 1]*v[:, 0])/spread)
