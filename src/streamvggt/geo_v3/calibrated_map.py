"""Build a calibrated nadir reconstruction and its global PGO constraints.

Raw network predictions remain available for ablation. The returned chain uses
new local camera centers, camera axes and point samples in a common frame. The
same final Sim(3) maps all three to ENU.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .calibrated_ray import (estimate_focal_scale, estimate_pointmap_depth_scale,
                             solve_calibrated_map_pose, unproject_depth)
from .state import GlobalChainState, SegmentSummary


def _sim3(transform):
    return (transform.R.detach().cpu().double().numpy(), float(transform.s),
            transform.t.detach().cpu().double().numpy())


def _camera_matrix(k, factor):
    k = np.array(k, dtype=float, copy=True)
    k[0, 0] *= factor
    k[1, 1] *= factor
    return k


def _fit_mask(frame):
    # Reserve every fifth match for diagnostics. The frontend (e.g. RoMa
    # filtering and TTT) has already seen these points.
    return np.arange(len(frame["points_enu"])) % 5 != 0


def _depth(frame, mask):
    return ((frame["sampled_points_model"][mask] - frame["center_model"])
            @ frame["rotation_c2w_model"][:, 2])


def _solve_poses(chain, origin, focal_scale):
    # Overlap deduplication follows assemble_trajectory, which keeps the later
    # segment. Each RGB frame contributes at most one map pose.
    candidates = {}
    for summary in chain.summaries:
        r, scale, t = _sim3(summary.transform)
        targets = summary.metadata.get("dom_point_camera_targets_enu") or {}
        for i, frame in enumerate(summary.metadata["calibrated_frames"]):
            if "points_enu" not in frame:
                continue
            prior = scale * (summary.trajectory_local[i] @ r.T) + t
            # Existing map-center targets provide XY for nadir cameras. Ignore
            # the height field, which comes from the predicted crop pose.
            if i in targets and np.isfinite(targets[i][:2]).all():
                prior[:2] = targets[i][:2]
            rotation = r @ frame["rotation_c2w_model"]
            g = summary.start_frame + i
            if g == 0:
                prior = origin
                rotation = frame.get("first_rotation_enu", rotation)
            candidates[g] = (frame, prior, rotation)

    solved, rejected = {}, Counter()
    for g, (frame, prior, rotation) in candidates.items():
        fit = _fit_mask(frame)
        k = _camera_matrix(frame["intrinsic"], focal_scale)
        pose = solve_calibrated_map_pose(frame["frame_pixels"][fit], frame["points_enu"][fit],
                                         k, prior, rotation)
        if pose["accepted"]:
            if g == 0:
                pose["center_enu"] = origin.copy()
                pose["rotation_c2w_enu"] = rotation.copy()
            solved[g] = pose
        else:
            rejected[pose["reason"]] += 1
    return solved, rejected


def _interpolate_segment(summary, solved, max_gap):
    """Fill short gaps in pose corrections and log-depth scale within one submap."""
    r, scale, t = _sim3(summary.transform)
    frames = summary.metadata["calibrated_frames"]
    indices = np.arange(len(frames))
    centers = scale * (summary.trajectory_local @ r.T) + t
    rotations = r @ np.stack([f["rotation_c2w_model"] for f in frames])
    observations, factors = {}, {}
    for i, frame in enumerate(frames):
        pose = solved.get(summary.start_frame + i)
        if pose is None:
            continue
        c, rot = pose["center_enu"], pose["rotation_c2w_enu"]
        observations[i] = c, rot
        if "points_enu" not in frame:
            continue
        fit = _fit_mask(frame)
        road = frame.get("is_road")
        estimate = estimate_pointmap_depth_scale(
            frame["sampled_points_model"][fit], frame["center_model"],
            frame["rotation_c2w_model"], c, rot, frame["points_enu"][fit], scale,
            is_road=road[fit] if road is not None else None)
        if estimate["accepted"]:
            factors[i] = estimate["depth_scale"]

    knots = np.array(list(observations), dtype=int)
    depth_knots = np.array(list(factors), dtype=int)
    if (len(depth_knots) < min(2, len(frames)) or depth_knots[0] > max_gap
            or indices[-1] - depth_knots[-1] > max_gap or np.any(np.diff(depth_knots) > max_gap)):
        return None
    delta = np.stack([v[0] for v in observations.values()]) - centers[knots]
    centers += np.column_stack([np.interp(indices, knots, column) for column in delta.T])
    dr = np.stack([v[1] for v in observations.values()]) @ rotations[knots].transpose(0, 2, 1)
    if len(knots) == 1:
        rotations = dr[0] @ rotations
    else:
        corrections = Slerp(knots, Rotation.from_matrix(dr))(np.clip(indices, knots[0], knots[-1]))
        rotations = corrections.as_matrix() @ rotations
    factors = np.exp(np.interp(indices, depth_knots, np.log(list(factors.values()))))
    return centers, rotations, factors, knots, depth_knots


def _segment_constraints(summary, geometry, focal_scale):
    """Rebuild all active point and camera constraints in the corrected local frame."""
    r, scale, t = _sim3(summary.transform)
    frames = summary.metadata["calibrated_frames"]
    centers, rotations, factors, knots, depth_knots = geometry
    local = ((centers - t) @ r / scale).astype(np.float32)
    models, targets = [], []
    for i in depth_knots:
        f = frames[i]
        fit = _fit_mask(f)
        if "is_road" in f and (fit & f["is_road"]).sum() >= 12:
            fit &= f["is_road"]
        # Cap contributions per frame so dense regions cannot dominate a submap.
        used = np.flatnonzero(fit)
        used = used[np.linspace(0, len(used) - 1, min(len(used), 32), dtype=int)]
        depth = _depth(f, used) * scale * factors[i]
        points = unproject_depth(f["frame_pixels"][used], depth,
                                 _camera_matrix(f["intrinsic"], focal_scale),
                                 centers[i], rotations[i])
        keep = np.isfinite(points).all(axis=1)
        models.append((points[keep] - t) @ r / scale)
        targets.append(f["points_enu"][used][keep])
    models, targets = np.concatenate(models), np.concatenate(targets)
    meta = {
        "dom_point_camera_targets_enu": {int(i): centers[i].copy() for i in knots},
        "dom_pts_model": models, "dom_pts_enu": targets,
        "road_pts_model": models, "road_dem_z_enu": targets[:, 2],
        "per_frame_R_c2w_model": r.T @ rotations,
        "calibrated_depth_scale": factors,
        "observed_pose": np.isin(np.arange(len(frames)), knots),
        "observed_depth": np.isin(np.arange(len(frames)), depth_knots),
        "map_registration_accepted": True,
    }
    return SegmentSummary(segment_id=summary.segment_id, start_frame=summary.start_frame,
                          end_frame=summary.end_frame, last_frame_idx=summary.last_frame_idx,
                          transform=summary.transform, trajectory_local=local, metadata=meta)


def prepare_calibrated_chain(chain, origin_enu, *, refine_focal=True, max_gap=12):
    """Build the pre-PGO chain from measured landmarks, without any reference track.

    Unsupported coverage leaves the input graph intact. This prevents a long
    unsupported interval from being assigned a spurious height or depth scale.
    """
    if not chain.summaries or any(len(s.metadata.get("calibrated_frames", [])) != len(s.trajectory_local)
                                  for s in chain.summaries):
        raise ValueError("Missing synchronized calibration data. Save a new AirZoo PGO bundle.")
    origin = np.asarray(origin_enu, dtype=float).reshape(3)
    first = chain.summaries[0].metadata["calibrated_frames"][0]
    factor = 1.0
    if refine_focal and "first_rotation_enu" in first and "points_enu" in first:
        fit = _fit_mask(first)
        factor = estimate_focal_scale(first["frame_pixels"][fit], first["points_enu"][fit],
                                      first["intrinsic"], origin, first["first_rotation_enu"])
    poses, rejected = _solve_poses(chain, origin, factor)
    stats = {"applied": False, "focal_scale": factor, "refine_focal": bool(refine_focal),
             "max_gap": max_gap, "observed_frames": len(poses), "rejected": dict(rejected),
             "unsupported_segments": []}
    corrected = GlobalChainState()
    for s in chain.summaries:
        geometry = _interpolate_segment(s, poses, max_gap)
        if geometry is None:
            stats["unsupported_segments"].append(int(s.segment_id))
            continue
        new = _segment_constraints(s, geometry, factor)
        corrected.summaries.append(new)
        corrected.trajectories.append(new.trajectory_local)
        corrected.transforms.append(new.transform)

    if stats["unsupported_segments"]:
        stats["reason"] = "insufficient_map_support"
        return chain, stats
    stats["applied"] = True
    stats["reason"] = "ok"
    stats["pose_median_reprojection_px"] = float(np.median(
        [v["reprojection_median_px"] for v in poses.values()]))
    stats["min_height_information"] = min(v["ray_height_information"] for v in poses.values())
    stats["depth_scale_p05_median_p95"] = np.quantile(
        np.concatenate([s.metadata["calibrated_depth_scale"] for s in corrected.summaries]),
        [.05, .5, .95]).tolist()
    return corrected, stats


def _summarize(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"count": 0}
    return {"count": len(a), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "rmse": float(np.sqrt(np.mean(a**2)))}


def export_calibrated_map(directory, raw, calibrated, transforms, trajectory, stats, frame_ids):
    """Write ENU cameras, calibrated point samples and optional full axial depths.

    Overlap ownership must match assemble_trajectory. The held-out pixel checks
    assess this calibration stage only, not an independent evaluation dataset.
    """
    directory.mkdir(parents=True, exist_ok=True)
    n = len(trajectory)
    owner = {}
    for original, summary, transform in zip(raw.summaries, calibrated.summaries, transforms):
        r, scale, _ = _sim3(transform)
        for i, frame in enumerate(original.metadata["calibrated_frames"]):
            owner[summary.start_frame + i] = (i, frame, original, summary, r, scale)
    if set(owner) != set(range(n)) or len(frame_ids) != n:
        raise ValueError("Frame ownership and trajectory differ")
    focal_scale = stats["focal_scale"]
    rotations, intrinsics, k_original, grids, depth_scales = [], [], [], [], []
    pose_mask, depth_mask = [], []
    errors_z, errors_xy, errors_px, road_mask = [], [], [], []
    first = owner[0][1]
    h, w = first["model_hw"]
    yy, xx = np.mgrid[0:h:16, 0:w:16]
    grid_uv = np.stack([xx, yy], axis=-1)
    full = None
    if "calibrated_depths_model" in owner[0][2].metadata:
        full = np.lib.format.open_memmap(directory / "depth_m.npy", mode="w+",
                                         dtype=np.float32, shape=(n, h, w))
    for g in range(n):
        i, f, original, summary, r, scale = owner[g]
        meta = summary.metadata
        c = trajectory[g]
        rotation = r @ meta["per_frame_R_c2w_model"][i]
        k = _camera_matrix(f["intrinsic"], focal_scale)
        k_model = _camera_matrix(f["intrinsic_model"], focal_scale)
        factor = scale * meta["calibrated_depth_scale"][i]
        rotations.append(rotation)
        intrinsics.append(k_model)
        k_original.append(k)
        depth_scales.append(factor)
        pose_mask.append(meta["observed_pose"][i])
        depth_mask.append(meta["observed_depth"][i])
        grid = unproject_depth(grid_uv, f["grid_depth_model"] * factor, k_model, c, rotation)
        grids.append(grid.astype(np.float32))
        if full is not None:
            d = original.metadata["calibrated_depths_model"][i] * factor
            full[g] = np.where(d > 0, d, np.nan)
        if "points_enu" not in f:
            continue
        check = ~_fit_mask(f)
        target = f["points_enu"][check]
        pixels = f["frame_pixels"][check]
        camera = (target - c) @ rotation
        reproj = camera[:, :2] / np.maximum(camera[:, 2:], 1e-6) * k.diagonal()[:2] + k[:2, 2]
        world = unproject_depth(pixels, _depth(f, check) * factor, k, c, rotation)
        errors_px.extend(np.linalg.norm(reproj - pixels, axis=1))
        errors_z.extend(np.abs(world[:, 2] - target[:, 2]))
        errors_xy.extend(np.linalg.norm(world[:, :2] - target[:, :2], axis=1))
        road_mask.extend(f["is_road"][check] if "is_road" in f else np.zeros(len(target), bool))
    if full is not None:
        full.flush()
    np.savez_compressed(directory / "calibrated_map.npz", frame_ids=frame_ids,
                        centers_enu=trajectory, rotation_c2w_enu=rotations,
                        intrinsic_model=intrinsics, intrinsic_original=k_original,
                        model_hw=np.array([h, w]), depth_m_per_model_unit=depth_scales,
                        pose_observed=pose_mask, depth_observed=depth_mask,
                        grid_uv=grid_uv, points_enu=np.stack(grids))
    stats.update(num_frames=n, pose_interpolated_frames=n - int(np.sum(pose_mask)),
                 depth_interpolated_frames=n - int(np.sum(depth_mask)),
                 dense_depth_exported=full is not None,
                 held_out={"point_abs_z_m": _summarize(errors_z),
                           "road_abs_z_m": _summarize(np.asarray(errors_z)[np.asarray(road_mask, bool)]),
                           "point_xy_m": _summarize(errors_xy),
                           "map_reprojection_px": _summarize(errors_px)})
