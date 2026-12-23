"""Shared GeoXel inference and first-pose-aligned trajectory evaluation."""
from __future__ import annotations

import csv
import errno
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .benchmark_data import SequenceData


def make_config(args):
    from streamvggt.geo_v3 import GeoV3Config

    # Match the public AMtown token/PGO setup, with dataset-specific camera
    # geometry supplied separately. Record all resolved defaults in metadata.
    return GeoV3Config(
        segment_length=args.segment_length, overlap=args.overlap, anchor_stride=args.anchor_stride,
        ttt_adaptation_type="token", geo_target_mode="dom_points", geo_ttt_v2_mode="token",
        geo_ttt_v2_steps=args.ttt_steps, geo_ttt_v2_kv_lr=args.ttt_lr,
        geo_ttt_v2_reg_weight=0.01, geo_ttt_v2_loss="mse", ttt_layers=args.ttt_layers,
        geo_consist_stride=4, geo_consist_max_corr=512, dense_reproj_z_weight=0.0,
        max_grad_norm=1.0, prefer_pnp_camera_targets=False, allow_raw_pnp_camera_targets=False,
        dem_z_direct_correct_enable=True, dem_z_camera_correct_enable=False,
        dem_z_camera_pgo_edges_enable=True, dem_z_road_direct_correct_enable=True,
        seg_pgo_enable=True, seg_pgo_use_overlap_consistency=True, seg_pgo_w_delta_reg=0.5,
        seg_pgo_use_point_edges=True, seg_pgo_w_point_xy=0.5, seg_pgo_w_point_z=0.1,
        seg_pgo_max_iter=50, seg_pgo_delta_clip=5.0,
        dom_point_edges_enable=True, dom_point_edges_road_only=True, dom_point_edges_max=512,
        dom_point_quality_min_road_frame_ratio=0.0, dom_point_camera_teacher_pgo_enable=True,
        dom_point_z_nonbuilding_fallback_enable=True, dom_point_bootstrap_enable=True,
        dom_point_prefer_point_bootstrap_transform=True, dom_point_bootstrap_max_points=4096,
        dom_point_bootstrap_anchor_align=True, dom_point_bootstrap_camera_recenter_enable=True,
        dom_point_bootstrap_agl_z_recenter_enable=True, dom_point_bootstrap_agl_z_weight=0.5,
        dom_point_ttt_enable=True, dom_point_ttt_pose_teacher_source="transform",
        dom_point_ttt_road_only=True, dom_point_camera_teacher_enable=True,
        dom_point_camera_teacher_source="frame_center", dom_point_ttt_camera_teacher_source="point_rays",
    )


def aligned_road_mask(road_path, dom_path, output):
    """GeoElevationQuery indexes masks by DOM pixels, so align their grids."""
    import rasterio
    from rasterio.warp import reproject, Resampling

    if road_path is None:
        return None
    with rasterio.open(dom_path) as dom, rasterio.open(road_path) as road:
        if (road.crs == dom.crs and road.transform == dom.transform and road.shape == dom.shape):
            return road_path
        target = output / "road_mask_dom.tif"
        with rasterio.open(target, "w", driver="GTiff", width=dom.width, height=dom.height,
                           count=1, dtype="uint8", crs=dom.crs, transform=dom.transform,
                           compress="deflate", nodata=0) as dst:
            reproject(source=rasterio.band(road, 1), destination=rasterio.band(dst, 1),
                      resampling=Resampling.nearest)
    return target


def json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def load_frame(path: Path):
    from streamvggt.utils.load_fn import load_and_preprocess_images
    for attempt in range(6):
        try:
            image = load_and_preprocess_images([str(path)], mode="crop")
            if image.ndim != 4 or image.shape[0] != 1:
                raise ValueError(f"expected [1,3,H,W], got {tuple(image.shape)}")
            return {"img": image}
        except BlockingIOError as exc:
            if exc.errno != errno.EAGAIN or attempt == 5:
                raise
            delay = min(8.0, 0.5 * (2 ** attempt))
            print(f"Image read retry {attempt + 1}/5: {path.name}, waiting {delay:.1f}s", flush=True)
            time.sleep(delay)


def evaluate(trajectory, rows, origin):
    from geoxel.geo import geodetic_to_enu
    gps = np.asarray([[row["lon"], row["lat"], row["alt"]] for row in rows], dtype=np.float64)
    gt = geodetic_to_enu(gps[:, 0], gps[:, 1], gps[:, 2], origin)
    pred = np.asarray(trajectory, dtype=np.float64)
    if pred.shape != gt.shape or not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError(f"trajectory has shape {pred.shape}; expected finite {gt.shape}")
    aligned = pred - pred[0] + gt[0]
    error = aligned - gt
    metrics = {
        "alignment_protocol": "first_pose_translation_only_no_scale",
        "ate_rmse_m": float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
        "xy_rmse_m": float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
        "z_rmse_m": float(np.sqrt(np.mean(error[:, 2] ** 2))),
        "last_frame_xy_err_m": float(np.linalg.norm(error[-1, :2])),
    }
    return metrics, gt, aligned, error


class SegmentFrames:
    """Decode only the requested slice. GeoV3Runner transfers it to the model device."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [load_frame(path) for path in self.paths[index]]
        return load_frame(self.paths[index])


def run_sequence(model, device, dtype, roma_model, data: SequenceData, output_dir, args, ttt_layers):
    import torch
    from geoxel.geo import load_geospatial_maps
    from geoxel.airzoo_postprocess import reconstruct_airzoo
    from streamvggt.geo_v3 import PGOConfig

    rows, image_paths = data.rows, data.paths
    origin = tuple(rows[0][key] for key in ("lon", "lat", "alt"))
    intrinsic, files = data.intrinsic, data.maps
    output_dir.mkdir(parents=True, exist_ok=True)
    road = files["road_mask"]
    if data.dataset == "UAVD4L":
        road = aligned_road_mask(road, files["dom"], output_dir)
    maps = load_geospatial_maps(files["dom"], files["dem"], origin,
                                building_mask_path=files["building_mask"], road_mask_path=road)
    try:
        frames = SegmentFrames(image_paths)
        cfg = make_config(SimpleNamespace(
            segment_length=args.segment_length, overlap=args.overlap,
            anchor_stride=args.anchor_stride, ttt_steps=args.ttt_steps,
            ttt_lr=args.ttt_lr, ttt_layers=ttt_layers,
        ))
        cfg.collect_calibrated_map = args.calibrated_map or args.save_pgo_bundle
        cfg.export_calibrated_depth = args.export_calibrated_depth
        save_vis_dir = str(output_dir / "matches") if args.save_matches else None
        if data.dataset == "UAVScenes":
            cfg.dom_point_bootstrap_camera_recenter_max_pitch_deg = 8.0
        camera_intrinsics = {data.image_hw: intrinsic}
        source = {"AirZoo synthetic": "airzoo", "UAVScenes": "uavscene", "UAVD4L": "uavd4l"}

        result = model.inference_with_geo_v3(
            frames=frames,
            dom_image=maps.dom_image,
            project_fn=maps.project_fn,
            anchor_world_xyz=torch.zeros(3, dtype=torch.float32, device=device),
            get_world_xyz_fn=None,
            image_paths=[str(path) for path in image_paths],
            inv_project_fn=maps.inv_project_fn,
            geo_elev=maps.geo_elev,
            dom_transform=maps.dom_transform,
            roma_model=roma_model,
            save_vis_dir=save_vis_dir,
            geo_v3_config=cfg,
            geo_v3_metadata={"dataset": source[data.dataset], "airzoo_intrinsics": camera_intrinsics,
                             "airzoo_default_intrinsic": intrinsic},
            heading_fn=None,
            dtype=dtype,
            gt_first_frame_rotation=data.rotation,
        )
        trajectory_frontend = np.asarray(result.geo_v3_trajectory, dtype=np.float32)
        chain = result.geo_v3_chain
        frame_ids = [row["frame_id"] for row in rows]
        pgo_cfg = PGOConfig(
            w_point_xy=0.5, w_point_z=0.0, max_iter=200, verbose=False,
            fix_rotation=args.pgo_fix_rotation, fix_scale=args.pgo_fix_scale,
            fix_map_registered_xy=args.pgo_fix_map_xy,
            w_camera_agl=args.pgo_camera_agl_weight,
            w_overlap_dom_z=args.pgo_dom_z_weight,
        )
        allow_partial = data.dataset == "AirZoo synthetic"
        recovery = {"allow_partial": allow_partial}

        def recover(missing):
            # Short holes are handled by the submap overlap graph. Avoid an
            # extra image pass unless registration was lost for several segments.
            if not any(b - a == 3 for a, b in zip(missing, missing[3:])):
                recovery["nadir_info"] = {"reason": "short_gaps"}
                return None, recovery["nadir_info"]
            import cv2
            from .nadir_recovery import recover_nadir

            print("[CalibratedMap] Checking nadir image motion against the DOM", flush=True)
            # Small keyframes are faster without a large OpenCV thread pool.
            threads = cv2.getNumThreads()
            try:
                cv2.setNumThreads(1)
                track, info = recover_nadir(image_paths, frame_ids, data.rotation, intrinsic, maps)
            finally:
                cv2.setNumThreads(threads)
            recovery.update(nadir_track=track, nadir_info=info)
            return track, info

        try:
            trajectory_before, trajectory_after_pgo, trajectory, report = reconstruct_airzoo(
                chain, frame_ids, np.zeros(3), pgo_cfg, output_dir,
                calibrated_map=args.calibrated_map, refine_focal=args.refine_focal,
                run_pgo=not args.no_post_pgo, vertical_scale=args.vertical_scale_propagation,
                allow_partial=allow_partial,
                recover=recover if allow_partial and getattr(args, "nadir_recovery", True) else None)
        finally:
            # Preserve raw observations for replay even if the solver fails.
            if args.save_pgo_bundle:
                from geoxel.postprocess_io import save_pgo_bundle
                save_pgo_bundle(output_dir / "pgo_bundle.npz", chain, {
                    "num_frames": len(rows), "origin_enu": [0.0, 0.0, 0.0],
                    "frame_ids": frame_ids, "calibrated_map": args.calibrated_map,
                    "refine_focal": args.refine_focal, "run_pgo": not args.no_post_pgo,
                    "vertical_scale_propagation": args.vertical_scale_propagation,
                    "fallback_count": chain.fallback_count,
                    "pgo_config": asdict(pgo_cfg), "geo_v3_config": asdict(cfg),
                    "origin_lon_lat_alt": list(origin), "variant": data.variant, **recovery,
                })
                print(f"[PGOReplay] saved: {output_dir / 'pgo_bundle.npz'}", flush=True)
    finally:
        maps.geo_elev.close()

    metrics, gt, aligned, error = evaluate(trajectory, rows, origin)
    frontend_metrics = evaluate(trajectory_frontend, rows, origin)[0]
    before_metrics = evaluate(trajectory_before, rows, origin)[0]
    pgo_metrics = evaluate(trajectory_after_pgo, rows, origin)[0]
    for stage, values in (("frontend", frontend_metrics), ("before_pgo", before_metrics), ("after_pgo", pgo_metrics),
                          ("final", metrics)):
        print(f"[EvalStage] {stage}: ATE={values['ate_rmse_m']:.3f} m "
              f"XY={values['xy_rmse_m']:.3f} m Z={values['z_rmse_m']:.3f} m", flush=True)
    np.save(output_dir / "trajectory_enu.npy", trajectory)
    np.save(output_dir / "trajectory_frontend.npy", trajectory_frontend)
    np.save(output_dir / "trajectory_before_pgo.npy", trajectory_before)
    np.save(output_dir / "trajectory_after_pgo.npy", trajectory_after_pgo)
    np.save(output_dir / "gps_enu.npy", gt)
    metadata = {
        "dataset": data.dataset,
        "sequence": data.sequence,
        "variant": data.variant,
        "num_frames": len(rows),
        "frame_ids": [row["frame_id"] for row in rows],
        "origin_lon_lat_alt": list(origin),
        "start_frame": args.start_frame,
        "stride": args.stride,
        "requested_num_frames": args.num_frames,
        "seed": args.seed,
        "frame_names": [p.name for p in image_paths],
        "map_files": {k: v.name if v else None for k, v in files.items()},
        "segment_length": args.segment_length,
        "overlap": args.overlap,
        "ttt_steps": args.ttt_steps,
        "ttt_lr": args.ttt_lr,
        "ttt_layers": ttt_layers,
        "roma": None if args.disable_roma else args.roma_variant,
        "post_pgo": not args.no_post_pgo,
        "checkpoint": args.checkpoint.name,
        "intrinsics": intrinsic,
        "evaluation": metrics,
        "evaluation_frontend": frontend_metrics,
        "evaluation_before_pgo": before_metrics,
        "evaluation_after_pgo": pgo_metrics,
        **report,
        "geo_v3_config": asdict(cfg),
        "inference_pose_prior": "first selected camera pose only",
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=json_value) + "\n", encoding="utf-8")
    with (output_dir / "per_frame_errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_id", "gt_e", "gt_n", "gt_u", "pred_e", "pred_n", "pred_u",
                         "error_3d_m", "error_xy_m", "error_z_m"])
        for index, row in enumerate(rows):
            writer.writerow([row["frame_id"], *gt[index], *aligned[index],
                             np.linalg.norm(error[index]), np.linalg.norm(error[index, :2]), error[index, 2]])
    return metadata
