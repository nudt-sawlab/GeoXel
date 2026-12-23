#!/usr/bin/env python3
"""Replay sparse AirZoo PGO on CPU without re-running the network."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def metrics(pred, gt):
    import numpy as np
    if pred.shape != gt.shape or not np.isfinite(pred).all():
        raise ValueError("expected a finite trajectory matching the ground truth shape")
    error = pred - pred[0] + gt[0] - gt
    return {
        "alignment_protocol": "first_pose_translation_only_no_scale",
        "ate_rmse_m": float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
        "xy_rmse_m": float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
        "z_rmse_m": float(np.sqrt(np.mean(error[:, 2] ** 2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gt", type=Path, help="optional evaluation only; never passed to PGO")
    parser.add_argument("--no-nadir-recovery", action="store_true",
                        help="ignore the saved camera recovery track and use segment overlap only")
    for name in ("fix-rotation", "fix-scale", "fix-map-xy", "calibrated-map",
                 "refine-focal", "vertical-scale-propagation", "pgo"):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--camera-agl-weight", type=float)
    parser.add_argument("--dom-z-weight", type=float)
    parser.add_argument("--dem-z-weight", type=float,
                        help="override the per-road-point DEM height residual weight")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("choose an empty --output-dir to preserve existing results")

    import numpy as np
    from geoxel.postprocess_io import load_pgo_bundle
    from geoxel.airzoo_postprocess import reconstruct_airzoo
    from streamvggt.geo_v3 import PGOConfig, assemble_trajectory

    chain, extra = load_pgo_bundle(args.bundle)
    saved_calibrated = extra.get("calibrated_map", False)
    calibrated = saved_calibrated if args.calibrated_map is None else args.calibrated_map
    vertical = (extra.get("vertical_scale_propagation", False)
                if args.vertical_scale_propagation is None else args.vertical_scale_propagation)
    if args.vertical_scale_propagation and args.calibrated_map is None:
        calibrated = False
    if args.calibrated_map and args.vertical_scale_propagation is None:
        vertical = False
    if calibrated and vertical:
        parser.error("--calibrated-map conflicts with --vertical-scale-propagation")
    if calibrated and not all(s.metadata.get("calibrated_frames") for s in chain.summaries):
        parser.error("This bundle lacks calibrated image observations. Re-run with --save-pgo-bundle.")
    refine_focal = extra.get("refine_focal", True) if args.refine_focal is None else args.refine_focal
    run_pgo = extra.get("run_pgo", True) if args.pgo is None else args.pgo
    cfg_values = dict(extra.get("pgo_config", {}))
    if saved_calibrated != calibrated:
        cfg_values.update(fix_rotation=calibrated, fix_scale=calibrated)
    for arg, key in ((args.fix_rotation, "fix_rotation"), (args.fix_scale, "fix_scale"),
                     (args.fix_map_xy, "fix_map_registered_xy"),
                     (args.camera_agl_weight, "w_camera_agl"),
                     (args.dom_z_weight, "w_overlap_dom_z"),
                     (args.dem_z_weight, "w_z_dem")):
        if arg is not None:
            cfg_values[key] = arg
    cfg = PGOConfig(**cfg_values)
    if any(not np.isfinite(w) or w < 0 for w in (cfg.w_camera_agl, cfg.w_overlap_dom_z, cfg.w_z_dem)):
        raise SystemExit("weights must be finite and >= 0")
    count = int(extra["num_frames"])
    origin = np.asarray(extra["origin_enu"], dtype=np.float64)
    frame_ids = extra.get("frame_ids", list(range(count)))
    if len(frame_ids) != count:
        parser.error("Frame IDs do not match the bundle's frame count")
    frontend = assemble_trajectory(chain, chain.transforms, count)

    def recover(_missing):
        return extra.get("nadir_track"), extra["nadir_info"]

    before, after, final, report = reconstruct_airzoo(
        chain, frame_ids, origin, cfg, args.output_dir, calibrated_map=calibrated,
        refine_focal=refine_focal, run_pgo=run_pgo, vertical_scale=vertical,
        allow_partial=extra.get("allow_partial", True),
        recover=recover if "nadir_info" in extra and not args.no_nadir_recovery else None)
    report.update(bundle=str(args.bundle.resolve()), num_frames=count,
                  frame_ids=frame_ids, post_pgo=run_pgo,
                  fallback_count=extra.get("fallback_count"))
    gt_path = args.gt or args.bundle.with_name("gps_enu.npy")
    if gt_path.is_file():
        # Load evaluation poses only after solving; they cannot affect inference.
        gt = np.load(gt_path, allow_pickle=False)
        for label, trajectory in (("frontend", frontend), ("before_pgo", before),
                                  ("after_pgo", after), ("final", final)):
            values = metrics(trajectory, gt)
            report[label] = values
            print(f"[EvalStage] {label}: ATE={values['ate_rmse_m']:.3f} m "
                  f"XY={values['xy_rmse_m']:.3f} m Z={values['z_rmse_m']:.3f} m", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, trajectory in (("trajectory_frontend", frontend), ("trajectory_before_pgo", before),
                             ("trajectory_after_pgo", after), ("trajectory_enu", final)):
        np.save(args.output_dir / f"{name}.npy", trajectory)
    (args.output_dir / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
