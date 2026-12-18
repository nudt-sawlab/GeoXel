"""Regression coverage for nadir ENU rotations and sparse CPU replay."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from geoxel.postprocess_io import load_pgo_bundle, save_pgo_bundle
from streamvggt.geo_v3.canonicalization import LocalModelTransform
from streamvggt.geo_v3.pgo import (
    _log_so3, _rodrigues, _pack_sim3, _apply_sim3,
    PGOConfig, refine_transforms_with_pgo, assemble_trajectory,
)
from streamvggt.geo_v3.state import GlobalChainState, SegmentSummary


@pytest.mark.parametrize("angle", [0.0, 1e-10, 179.99, 179.99999, 180.0])
def test_rotation_roundtrip_including_half_turn(angle):
    axis = np.array([0.3, -0.4, 0.5])
    axis /= np.linalg.norm(axis)
    rotation = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
    np.testing.assert_allclose(_rodrigues(_log_so3(rotation)), rotation, atol=1e-10)


def make_chain():
    # AirZoo frame 200: the nadir ENU rotation is an exact half turn.
    yaw = np.deg2rad(202.5388497527586)
    rotation = np.array([[np.cos(yaw), np.sin(yaw), 0.0],
                         [np.sin(yaw), -np.cos(yaw), 0.0], [0.0, 0.0, -1.0]])
    transform = LocalModelTransform(
        anchor_world_xyz=torch.zeros(3, dtype=torch.float64),
        R=torch.tensor(rotation), s=torch.tensor(300.0, dtype=torch.float64),
        t=torch.zeros(3, dtype=torch.float64),
    )
    local = np.array([[0.0, 0.0, 0.0], [.1, .2, -.1], [.2, .3, -.2]])
    points = np.array([[x, y, 1.0] for x in (-.4, .4) for y in (-.4, .4)])
    targets = transform.model_to_world(torch.tensor(points)).numpy()
    summary = SegmentSummary(
        segment_id=0, start_frame=0, end_frame=3, last_frame_idx=2,
        trajectory_local=local, transform=transform,
        metadata={"dom_pts_model": points, "dom_pts_enu": targets,
                  "road_pts_model": points, "road_dem_z_enu": targets[:, 2],
                  "visual_ground_points_model_by_frame": {0: points},
                  "visual_ground_dem_z_by_frame": {0: targets[:, 2]}},
    )
    return GlobalChainState(summaries=[summary], transforms=[transform], trajectories=[local])


def test_nadir_sim3_preserves_camera_and_ground_geometry():
    chain = make_chain()
    summary = chain.summaries[0]
    transform = summary.transform
    packed = _pack_sim3(transform.R.numpy(), transform.t.numpy(), float(transform.s))
    points = np.vstack((summary.trajectory_local, summary.metadata["dom_pts_model"]))
    np.testing.assert_allclose(
        _apply_sim3(packed, points), transform.model_to_world(torch.tensor(points)).numpy(),
        atol=1e-8,
    )


def test_pgo_keeps_an_already_satisfied_nadir_solution():
    chain = make_chain()
    before = assemble_trajectory(chain, chain.transforms, 3)
    transforms, stats = refine_transforms_with_pgo(
        chain, cfg=PGOConfig(w_point_xy=1.0, w_point_z=1.0, max_iter=30))
    after = assemble_trajectory(chain, transforms, 3)
    assert stats["init_cost"] < 1e-12
    np.testing.assert_allclose(after, before, atol=1e-6)


def test_sparse_replay_preserves_constraints_and_int_frame_keys(tmp_path):
    chain = make_chain()
    bundle = tmp_path / "pgo_bundle.npz"
    save_pgo_bundle(bundle, chain, {"num_frames": 3, "origin_enu": [0., 0., 0.]})
    restored, extra = load_pgo_bundle(bundle)
    assert extra["num_frames"] == 3
    ground = restored.summaries[0].metadata["visual_ground_points_model_by_frame"]
    assert list(ground) == [0]
    np.testing.assert_array_equal(ground[0], chain.summaries[0].metadata["visual_ground_points_model_by_frame"][0])
    np.testing.assert_allclose(assemble_trajectory(restored, restored.transforms, 3),
                               assemble_trajectory(chain, chain.transforms, 3))


def test_segment_pgo_keeps_an_already_satisfied_nadir_solution():
    from streamvggt.geo_v3.pgo import SegmentPGOConfig, refine_segment_pgo
    chain = make_chain()
    summary = chain.summaries[0]
    refined, delta, stats = refine_segment_pgo(
        model_pts=summary.trajectory_local, transform_init=summary.transform,
        dom_targets_enu={}, prev_M0_overlap=None, t0_transform=None,
        overlap_len=0, seg_id=0,
        cfg=SegmentPGOConfig(use_point_edges=True, w_point_z=1.0),
        point_model=summary.metadata['dom_pts_model'],
        point_targets_enu=summary.metadata['dom_pts_enu'],
    )
    assert stats['init_cost'] < 1e-12
    np.testing.assert_allclose(refined.R, summary.transform.R, atol=1e-10)
    np.testing.assert_allclose(refined.t, summary.transform.t, atol=1e-8)
    np.testing.assert_array_equal(delta, 0.0)
