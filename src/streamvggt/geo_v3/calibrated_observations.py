"""Collect synchronized post-TTT camera and point observations for map calibration."""
from __future__ import annotations

import numpy as np
import torch

from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri
from .pointmap_consistency import calibrated_frame_geometry, sample_points


@torch.no_grad()
def capture_frame_geometry(segment, index, pose, pointmap, match, *, export_depth=False):
    """Keep original pixel coordinates and the actual resize/crop pixel transform.

    The depth source is the point head in the camera frame of the *same* forward
    pass. Subsequent segment pose updates must not change these source depths.
    """
    frame = segment.frames[index]
    hw = tuple(frame["img"].shape[-2:])
    k_model, affine, calibration = calibrated_frame_geometry(segment, index, frame)
    extr, k_pred = pose_encoding_to_extri_intri(pose.reshape(1, 1, -1).float(), hw)
    extr = extr[0, 0]
    rotation = extr[:, :3].T
    center = -rotation @ extr[:, 3]
    points = pointmap.reshape(*hw, 3)
    data = {
        "intrinsic": np.asarray(calibration["K_original"]),
        "intrinsic_model": k_model,
        "model_hw": list(hw),
        "rotation_c2w_model": rotation.cpu().numpy(),
        "center_model": center.cpu().numpy(),
        "predicted_focal": k_pred[0, 0].diagonal()[:2].cpu().numpy(),
    }
    if index == 0 and segment.start_frame == 0 and segment.gt_rotation is not None:
        data["first_rotation_enu"] = np.asarray(segment.gt_rotation, dtype=np.float64)

    if match is not None and match.get("enu_positions") is not None:
        xyz = np.asarray(match["enu_positions"], dtype=np.float64)
        uv = np.asarray(match["frame_pixels"], dtype=np.float64)
        if (match["query_H"], match["query_W"]) != tuple(calibration["original_hw"]):
            raise ValueError("Map pixels and calibrated image dimensions differ")
        if xyz.shape == (len(uv), 3) and len(uv):
            model_uv = uv @ affine[:2, :2].T + affine[:2, 2]
            valid = (np.isfinite(xyz).all(axis=1) & np.isfinite(model_uv).all(axis=1)
                     & (model_uv >= 0).all(axis=1)
                     & (model_uv <= np.array(hw[::-1]) - 1).all(axis=1))
            if valid.any():
                pixels = torch.as_tensor(model_uv[valid], device=points.device, dtype=points.dtype)
                samples = sample_points(points, pixels, hw)
                data.update(frame_pixels=uv[valid], points_enu=xyz[valid],
                            sampled_points_model=samples.cpu().numpy())
                if match.get("is_road") is not None:
                    data["is_road"] = np.asarray(match["is_road"], dtype=bool)[valid]

    # Sparse regular samples keep unobserved frames verifiable during CPU replay.
    data["grid_depth_model"] = ((points[::16, ::16] - center) @ rotation[:, 2]).cpu().numpy()
    depth = ((points - center) @ rotation[:, 2]).cpu().numpy() if export_depth else None
    return data, depth
