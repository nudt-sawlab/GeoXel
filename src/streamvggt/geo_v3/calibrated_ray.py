"""Metric pose and depth from calibrated query pixels and DOM/DEM landmarks."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _valid_intrinsic(k):
    return (k.shape == (3, 3) and np.isfinite(k).all()
            and min(k[0, 0], k[1, 1]) > 0
            and np.allclose(k[2], [0, 0, 1]) and np.allclose(k[[0, 1], [1, 0]], 0))


def _valid_rotation(r):
    return (r.shape == (3, 3) and np.isfinite(r).all()
            and np.allclose(r.T @ r, np.eye(3), atol=1e-4) and np.linalg.det(r) > 0)


def estimate_focal_scale(pixels, points_enu, intrinsic, first_center, first_rotation):
    """Bounded shared focal correction using the known initial pose only.

    Require angular spread, low radial dispersion and reprojection improvement.
    The fitted factor absorbs both calibration and map scale errors.
    """
    k = np.asarray(intrinsic, dtype=float)
    r = np.asarray(first_rotation, dtype=float)
    if not _valid_intrinsic(k) or not _valid_rotation(r):
        return 1.0
    camera = (np.asarray(points_enu) - first_center) @ r
    measured = np.asarray(pixels) - k[:2, 2]
    keep = ((camera[:, 2] > 0) & np.isfinite(camera).all(axis=1)
            & np.isfinite(measured).all(axis=1))
    camera, measured = camera[keep], measured[keep]
    projected = camera[:, :2] / camera[:, 2:] * k.diagonal()[:2]
    radial = np.linalg.norm(projected, axis=1)
    use = radial > 0.08 * min(k.diagonal()[:2])
    if use.sum() < 24:
        return 1.0
    projected, measured = projected[use], measured[use]
    covariance = np.cov((projected / k.diagonal()[:2]).T)
    if np.linalg.eigvalsh(covariance)[0] < 1e-3:
        return 1.0
    ratios = (measured * projected).sum(axis=1) / radial[use]**2
    scale = float(np.median(ratios))
    old = np.median(np.linalg.norm(measured - projected, axis=1))
    new = np.median(np.linalg.norm(measured - scale * projected, axis=1))
    if (0.90 <= scale <= 1.10 and np.median(np.abs(ratios - scale)) < 0.02
            and new < min(8.0, 0.8 * old)):
        return scale
    return 1.0


def solve_calibrated_map_pose(
    pixels, points_enu, intrinsic, center_prior_enu, rotation_c2w_prior_enu, *,
    xy_sigma_m=2.0, rotation_sigma_deg=2.0, pixel_sigma_px=3.0,
    min_points=12, max_nfev=60, max_median_reprojection_px=8.0,
    max_rotation_delta_deg=12.0, max_center_xy_delta_m=10.0,
):
    """Fit all pose coordinates without a vertical translation prior.

    The ray normal matrix provides an initial estimate independent of the
    network's depth. Angular spread and positive depth guard against rank
    deficiency. An XY prior is appropriate for nadir map footprints. The weak
    rotation prior penalizes changes to camera tilt, leaving yaw free.
    """
    uv, xyz, k, c0, r0 = (np.asarray(value, dtype=np.float64) for value in
                          (pixels, points_enu, intrinsic, center_prior_enu, rotation_c2w_prior_enu))
    result = {"accepted": False}

    def reject(reason):
        return {**result, "reason": reason}

    if (uv.ndim != 2 or uv.shape[1] != 2 or xyz.shape != (len(uv), 3)
            or not _valid_intrinsic(k) or not _valid_rotation(r0)
            or c0.shape != (3,) or not np.isfinite(c0).all()):
        return reject("invalid_inputs")
    sigma = np.array([xy_sigma_m, rotation_sigma_deg, pixel_sigma_px])
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Noise scales must be finite and positive")
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(xyz).all(axis=1)
    uv, xyz = uv[valid], xyz[valid]
    result["n_points"] = len(uv)
    if len(uv) < max(min_points, 6):
        return reject("too_few_points")

    focal, principal = k.diagonal()[:2], k[:2, 2]
    xy = (uv - principal) / focal
    spread = np.linalg.eigvalsh(np.cov(xy.T))
    if (spread[0] < 1e-4 or spread.sum() < 2e-3
            or np.linalg.matrix_rank(xyz - xyz.mean(axis=0), tol=1e-5) < 2):
        return reject("insufficient_spread")
    directions = np.column_stack((xy, np.ones(len(xy)))) @ r0.T
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    normal = projectors.mean(axis=0)
    # Eliminate XY nuisance translation before measuring height information.
    info_z = normal[2, 2] - normal[2, :2] @ np.linalg.solve(normal[:2, :2], normal[:2, 2])
    result["ray_height_information"] = float(info_z)
    if info_z < 1e-3:
        return reject("weak_height")
    initial = np.linalg.solve(normal, np.einsum("nij,nj->i", projectors, xyz) / len(xyz))
    if np.median((xyz - initial) @ r0[:, 2]) <= 0:
        return reject("negative_depth")

    def project(c, r):
        camera = (xyz - c) @ r
        return camera[:, :2] / np.maximum(camera[:, 2:], 1e-6) * focal + principal, camera[:, 2]

    def residual(params):
        r = r0 @ Rotation.from_rotvec(params[3:]).as_matrix()
        pred, _ = project(params[:3], r)
        e = (pred - uv) / pixel_sigma_px
        # Apply soft-L1 to the 2D pixel norm BEFORE normalizing by match count.
        # Thus thousands of correlated RoMa pixels cannot drown out the priors.
        robust = np.sqrt(2 / (1 + np.sqrt(1 + (e * e).sum(axis=1))))
        image = e * (robust / np.sqrt(len(e)))[:, None]
        return np.r_[image.ravel(), (params[:2] - c0[:2]) / xy_sigma_m,
                     (r[:, 2] - r0[:, 2]) / np.deg2rad(rotation_sigma_deg)]

    start = np.r_[c0[:2], initial[2], 0., 0., 0.]
    try:
        solution = least_squares(residual, start, max_nfev=max_nfev)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return reject("solver_error")
    result.update(solver_nfev=int(solution.nfev), solver_success=bool(solution.success))
    if not solution.success or not np.isfinite(solution.x).all():
        return reject("solver_failed")
    center = solution.x[:3]
    rotation = r0 @ Rotation.from_rotvec(solution.x[3:]).as_matrix()
    pred, depth = project(center, rotation)
    error = np.linalg.norm(pred - uv, axis=1)
    result.update(reprojection_median_px=float(np.median(error)),
                  rotation_delta_deg=float(np.rad2deg(np.linalg.norm(solution.x[3:]))))
    if np.mean(depth > 1e-3) < 0.98:
        return reject("negative_depth")
    if np.median(error) > max_median_reprojection_px or np.mean(error < 3 * pixel_sigma_px) < 0.5:
        return reject("reprojection")
    if result["rotation_delta_deg"] > max_rotation_delta_deg:
        return reject("rotation_delta")
    if np.linalg.norm(center[:2] - c0[:2]) > max_center_xy_delta_m:
        return reject("xy_delta")
    return {**result, "accepted": True, "reason": "ok",
            "center_enu": center, "rotation_c2w_enu": rotation}


def estimate_pointmap_depth_scale(
    sampled_points_model, camera_center_model, rotation_c2w_model,
    camera_center_enu, rotation_c2w_enu, points_enu, segment_scale, *,
    is_road=None, min_points=12,
):
    """Fit one positive multiplier to axial depths, preserving relative relief."""
    points_model = np.asarray(sampled_points_model, dtype=float)
    targets = np.asarray(points_enu, dtype=float)
    if points_model.shape != targets.shape or points_model.ndim != 2 or points_model.shape[1] != 3:
        raise ValueError("Expected two matching (N,3) point clouds")
    if not np.isfinite(segment_scale) or segment_scale <= 0:
        raise ValueError("Expected a positive segment scale")
    pred = (points_model - camera_center_model) @ np.asarray(rotation_c2w_model)[:, 2]
    pred *= segment_scale
    reference = (targets - camera_center_enu) @ np.asarray(rotation_c2w_enu)[:, 2]
    valid = (np.isfinite(pred) & np.isfinite(reference) & (pred > 1e-5) & (reference > 1e-5))
    if is_road is not None:
        road = np.asarray(is_road, dtype=bool)
        if road.shape != valid.shape:
            raise ValueError("Road mask must contain one value per match")
        if (road & valid).sum() >= min_points:
            valid &= road
    ratios = reference[valid] / pred[valid]
    if len(ratios) < min_points:
        return {"accepted": False, "reason": "too_few_positive_depths"}
    scale = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - scale)))
    if not 0.25 <= scale <= 4.0 or mad > 0.1 * scale:
        return {"accepted": False, "reason": "depth_scale_or_dispersion"}
    return {"accepted": True, "depth_scale": scale, "depth_scale_mad": mad, "n": len(ratios)}


def unproject_depth(pixels, depth, intrinsic, center, rotation):
    """Unproject axial depth in metres with the matching pixel-space calibration."""
    pixels, depth = np.asarray(pixels), np.asarray(depth)
    if pixels.shape != depth.shape + (2,):
        raise ValueError("Depth and pixel shapes must match")
    normalized = (pixels - intrinsic[:2, 2]) / intrinsic.diagonal()[:2]
    camera = np.concatenate((normalized * depth[..., None], depth[..., None]), axis=-1)
    world = camera @ rotation.T + center
    world[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return world
