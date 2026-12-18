"""CPU checks for public entry points using tiny synthetic inputs."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import torch
from PIL import Image
from rasterio.transform import from_origin

from geoxel import benchmark
from geoxel.benchmark_data import ecef_to_enu_rotation
from geoxel.postprocess_io import load_pgo_bundle
from streamvggt.geo_v3.canonicalization import build_local_model_transform
from streamvggt.geo_v3.state import GlobalChainState, SegmentSummary


def make_maps(directory, uavd4l=False):
    files = (["DOM_wgs84.tif", "DEM/allfeicuiwan_wgs84.tif", "road_mask.tif"] if uavd4l
             else ["dom.tif", "dem.tif", "road_mask.tif", "building_mask.tif"])
    for name in files:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=16, width=16, count=1,
                           dtype="uint8", crs="EPSG:4326", transform=from_origin(9.99, 20.01, .002, .002)) as dst:
            dst.write(np.ones((1, 16, 16), dtype=np.uint8))


def fixture_dataset(root, dataset):
    rotation = np.diag([1., -1., -1.])
    if dataset == "syncity-6":
        sequence = root / "Region" / "Region_seq1"
        photos = sequence / "Region_seq1@300@0@sunny"
        photos.mkdir(parents=True)
        for pitch in ("0_30", "30_60", "00"):
            (sequence / f"Region_seq1@300@{pitch}@night").mkdir()
        poses = photos.with_suffix(".txt")
        # The missing frame ID 1 must never shift the associations for later frames.
        poses.write_text("".join(f"{i}.jpg 10 20 {100+i} 0 0 0\n" for i in range(4)))
        matrix = np.eye(4)
        matrix[:3, :3] = ecef_to_enu_rotation(10, 20).T @ rotation
        np.save(photos.with_suffix(".npy"), {"0": matrix})
        make_maps(sequence / "Region_seq1_DOM")
        name = photos.name
    else:
        (root / "poses").mkdir()
        name = "feicuiwan_sim_seq1_1fps" if dataset == "uavd4l" else "interval1_AMtown01"
        photos = root / "images" / name
        if dataset == "uavscenes":
            photos /= "interval1_CAM"
        photos.mkdir(parents=True)
        poses = root / "poses" / f"{name}.txt"
        poses.write_text("".join(f"{i}_0.png 10 20 {100+i} 0 0 0\n" for i in (0, 2, 3)))
        if dataset == "uavscenes":
            make_maps(photos.parent / "interval1_DOM")
            transform = np.eye(4)
            transform[:3, :3] = rotation
            info = dict(OriginalImageName="0_0.png", T4x4=transform.tolist(),
                        P3x3=[[100., 0., 32.], [0., 100., 24.], [0., 0., 1.]])
            (photos.parent / "sampleinfos_interpolated.json").write_text(json.dumps([info]))
        else:
            camera = dict(fx=100., fy=100., cx=32., cy=24., width=64, height=48)
            (root / "intrinsics.json").write_text(json.dumps(camera))
            make_maps(root / "dom" / "allfeicuiwan", uavd4l=True)
    for i in (0, 2, 3):
        Image.new("RGB", (64, 48)).save(photos / f"{i}_0.png")
    return name


class SyntheticFrontend:
    def inference_with_geo_v3(self, **kwargs):
        assert [Path(p).name for p in kwargs["image_paths"]] == ["0_0.png", "2_0.png", "3_0.png"]
        assert len(kwargs["frames"][:2]) == 2
        rotation = np.diag([1., -1., -1.])
        np.testing.assert_allclose(kwargs["gt_first_frame_rotation"], rotation, atol=1e-6)
        assert "airzoo_gt_enu" not in kwargs["geo_v3_metadata"]
        assert kwargs["get_world_xyz_fn"] is None
        intrinsic = kwargs["geo_v3_metadata"]["airzoo_default_intrinsic"]
        transform = build_local_model_transform(np.zeros(3))
        centers = np.array([[0., 0., z] for z in (0., 2., 3.)])
        targets = np.array([[x, y, -100.] for x in range(-40, 41, 10) for y in range(-30, 31, 10)])
        frames, depths = [], []
        for i, center in enumerate(centers):
            depth = np.full((32, 48), (100. + center[2]) / 2.)
            frame = dict(model_hw=depth.shape, intrinsic=intrinsic, intrinsic_model=intrinsic,
                         center_model=center, rotation_c2w_model=rotation,
                         grid_depth_model=depth[::16, ::16])
            if i == 0:
                frame["first_rotation_enu"] = rotation
            if i != 1:
                camera = (targets - center) @ rotation
                pixels = camera[:, :2] / camera[:, 2:] * intrinsic.diagonal()[:2] + intrinsic[:2, 2]
                frame.update(frame_pixels=pixels, points_enu=targets,
                             sampled_points_model=(targets - center) / 2. + center)
            frames.append(frame)
            depths.append(depth)
        summary = SegmentSummary(segment_id=0, start_frame=0, end_frame=3, last_frame_idx=2,
                                 transform=transform, trajectory_local=centers,
                                 metadata=dict(calibrated_frames=frames, calibrated_depths_model=depths))
        chain = GlobalChainState(summaries=[summary], transforms=[transform], trajectories=[centers])
        return SimpleNamespace(geo_v3_chain=chain, geo_v3_trajectory=centers)


@pytest.mark.parametrize("dataset", ["uavscenes", "syncity-6", "uavd4l"])
def test_dataset_to_summary_without_gpu(tmp_path, monkeypatch, dataset):
    name = fixture_dataset(tmp_path, dataset)
    output = tmp_path / "results"
    checkpoint = tmp_path / "weights.pth"
    checkpoint.touch()
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setattr(benchmark, "load_models", lambda args: (
        SyntheticFrontend(), torch.device("cpu"), torch.float32, None))
    args = [dataset, "--data-root", str(tmp_path), "--start-frame", "0", "--stride", "1",
            "--num-frames", "0", "--output-root", str(output), "--checkpoint", str(checkpoint),
            "--save-pgo-bundle", "--export-calibrated-depth"]
    if dataset == "uavd4l":
        args += ["--sequence", name]
    assert benchmark.main(args + ["--dry-run"]) == 0
    assert not output.exists()
    assert benchmark.main(args) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["counts"] == {"complete": 1}
    assert report["evaluated_frames"] == 3
    assert report["pooled"]["ate_rmse_m"] < 1e-4
    assert report["results"][0]["calibration_applied"]
    assert report["results"][0]["pgo_success"]
    folder = output / report["results"][0]["sequence"]
    assert len((folder / "per_frame_errors.csv").read_text().splitlines()) == 4
    with np.load(folder / "calibrated_map.npz") as geometry:
        depth = np.load(folder / "depth_m.npy")
        np.testing.assert_array_equal(geometry["pose_observed"], [True, False, True])
        points = geometry["points_enu"]
        np.testing.assert_allclose(points[..., 2], -100., atol=1e-5)
        np.testing.assert_allclose(geometry["centers_enu"][:, None, None, 2] - points[..., 2],
                                   depth[:, ::16, ::16], atol=1e-5)
    restored, _ = load_pgo_bundle(folder / "pgo_bundle.npz")
    assert "calibrated_depths_model" not in restored.summaries[0].metadata
    assert len(restored.summaries[0].metadata["calibrated_frames"]) == 3
    with pytest.raises(SystemExit, match="preserve existing"):
        benchmark.main(args)


def test_summary_excludes_incomplete_runs_and_pools_squared_errors(tmp_path):
    results = [{"sequence": "one", "status": "complete", "num_frames": 2,
                "ate_rmse_m": 5., "xy_rmse_m": 3., "z_rmse_m": 4.},
               {"sequence": "two", "status": "complete", "num_frames": 6,
                "ate_rmse_m": 0., "xy_rmse_m": 0., "z_rmse_m": 0.},
               {"sequence": "missing", "status": "skipped", "error": "missing poses"},
               {"sequence": "failed", "status": "failed", "num_frames": 100}]
    benchmark.write_summary(tmp_path, "syncity-6", results[:1])
    results[1].update(ate_rmse_m=2., xy_rmse_m=2.)
    summary = benchmark.write_summary(tmp_path, "syncity-6", results)
    assert summary["evaluated_frames"] == 8
    assert summary["sequence_mean"]["ate_rmse_m"] == 3.5
    assert summary["pooled"]["ate_rmse_m"] == pytest.approx(np.sqrt(74 / 8))
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["sequence"] for r in rows[-2:]] == ["sequence_mean", "pooled"]
    assert rows[2]["error"] == "missing poses"


def test_partial_run_keeps_completed_metrics(tmp_path, monkeypatch):
    name = fixture_dataset(tmp_path, "syncity-6")
    base = tmp_path / "Region" / "Region_seq1"
    for weather in ("cloudy", "foggy"):
        variant = base / name.replace("sunny", weather)
        variant.mkdir()
        if weather == "foggy":
            continue
        for suffix in (".txt", ".npy"):
            variant.with_suffix(suffix).write_bytes((base / name).with_suffix(suffix).read_bytes())
        (variant / "0_0.png").write_bytes((base / name / "0_0.png").read_bytes())

    class FailOnce(SyntheticFrontend):
        def inference_with_geo_v3(self, **kwargs):
            if "cloudy" in kwargs["image_paths"][0]:
                raise RuntimeError("simulated inference error")
            return super().inference_with_geo_v3(**kwargs)

    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setattr(benchmark, "load_models", lambda args: (
        FailOnce(), torch.device("cpu"), torch.float32, None))
    output = tmp_path / "output"
    result = benchmark.main(["syncity-6", "--data-root", str(tmp_path), "--checkpoint", __file__,
                             "--start-frame", "0", "--stride", "1", "--num-frames", "0",
                             "--output-root", str(output)])
    assert result == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["counts"] == {"failed": 1, "skipped": 1, "complete": 1}
    assert summary["evaluated_frames"] == 3
    assert summary["results"][0]["error"] == "simulated inference error"
    assert summary["pooled"]["z_rmse_m"] < 1e-4
