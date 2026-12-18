import numpy as np
from scipy.spatial.transform import Rotation

from streamvggt.geo_v3.calibrated_ray import (
    estimate_focal_scale,
    estimate_pointmap_depth_scale,
    unproject_depth,
    solve_calibrated_map_pose,
)


def _project(points, center, rotation, intrinsic):
    camera = (points - center) @ rotation
    pixels = camera[:, :2] / camera[:, 2:3] * intrinsic[[0, 1], [0, 1]] + intrinsic[:2, 2]
    return pixels


def test_calibrated_map_pose_recovers_height_with_soft_xy_and_tilt_priors():
    rng = np.random.default_rng(7)
    intrinsic = np.array([[1100.0, 0, 800.0], [0, 1090.0, 600.0], [0, 0, 1]])
    rotation = Rotation.from_euler("xyz", [np.pi - 0.04, 0.025, -0.08]).as_matrix()
    center = np.array([20.0, -15.0, 320.0])
    ground = np.column_stack((rng.uniform(-130, 130, 300),
                              rng.uniform(-90, 90, 300),
                              rng.normal(0.0, 3.0, 300)))
    pixels = _project(ground, center, rotation, intrinsic)
    pixels += rng.normal(0.0, 0.35, pixels.shape)
    prior_center = center + np.array([0.6, -0.5, -75.0])
    prior_rotation = rotation @ Rotation.from_euler("xyz", [0.0, 0.012, -0.007]).as_matrix()

    result = solve_calibrated_map_pose(
        pixels, ground, intrinsic, prior_center, prior_rotation,
        xy_sigma_m=2.0, rotation_sigma_deg=2.0, pixel_sigma_px=2.0,
    )

    assert result["accepted"]
    assert abs(result["center_enu"][2] - center[2]) < 3.0
    assert np.linalg.norm(result["center_enu"][:2] - prior_center[:2]) < 2.0
    assert result["reprojection_median_px"] < 1.0


def test_first_pose_focal_correction_requires_angular_spread():
    k = np.array([[250., 0., 320.], [0., 250., 240.], [0., 0., 1.]])
    center = np.zeros(3)
    rotation = np.diag([1., -1., -1.])
    ground = np.array([[x, y, -100.] for x in np.linspace(-30, 30, 9)
                       for y in np.linspace(-20, 20, 8)])
    pixels = _project(ground, center, rotation, k)
    pixels = k[:2, 2] + 0.97 * (pixels - k[:2, 2])
    np.testing.assert_allclose(estimate_focal_scale(pixels, ground, k, center, rotation), 0.97)
    pixels[:, 0] = 320.
    ground[:, 0] = 0.
    assert estimate_focal_scale(pixels, ground, k, center, rotation) == 1.
    result = solve_calibrated_map_pose(pixels, ground, k, center, rotation)
    assert not result["accepted"] and result["reason"] == "insufficient_spread"


def test_depth_scale_and_calibrated_pointmap_projection():
    intrinsic = np.array([[80.0, 0, 1.0], [0, 80.0, 1.0], [0, 0, 1]])
    h = w = 4
    center_model = np.zeros(3)
    rotation_model = np.eye(3)
    center_enu = np.array([5.0, 6.0, 100.0])
    rotation_enu = np.diag([1.0, -1.0, -1.0])
    scale = 2.0
    depth_scale = 1.5
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    z_model = np.full((h, w), 40.0)
    points_model = np.stack(((xx - 1) * z_model / 80,
                             (yy - 1) * z_model / 80,
                             z_model), axis=-1)
    targets = points_model.reshape(-1, 3) * (scale * depth_scale)
    target_enu = targets @ rotation_enu.T + center_enu
    points_for_scale = points_model.reshape(-1, 3)
    target_for_scale = target_enu
    estimate = estimate_pointmap_depth_scale(
        points_for_scale, center_model, rotation_model,
        center_enu, rotation_enu, target_for_scale, scale,
    )
    assert estimate["accepted"]
    np.testing.assert_allclose(estimate["depth_scale"], depth_scale, atol=1e-6)

    cloud = unproject_depth(np.stack([xx, yy], axis=-1),
                            z_model * scale * estimate["depth_scale"], intrinsic,
                            center_enu, rotation_enu)
    np.testing.assert_allclose(cloud.reshape(-1, 3), target_enu)
    pixels = np.zeros((3, 2))
    invalid = unproject_depth(pixels, np.array([0., -1., np.nan]), intrinsic, center_enu, rotation_enu)
    assert np.isnan(invalid).all()
    result = estimate_pointmap_depth_scale(
        -points_for_scale, center_model, rotation_model,
        center_enu, rotation_enu, target_for_scale, scale,
    )
    assert not result["accepted"] and result["reason"] == "too_few_positive_depths"
