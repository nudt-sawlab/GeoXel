"""Shared synthetic AirZoo reconstruction stage for live inference and CPU replay."""
from __future__ import annotations

from dataclasses import asdict

from streamvggt.geo_v3 import (apply_vertical_scale_propagation, assemble_trajectory,
                               refine_transforms_with_pgo)
from streamvggt.geo_v3.calibrated_map import export_calibrated_map, prepare_calibrated_chain


def reconstruct_airzoo(chain, frame_ids, origin, pgo_config, output_dir, *,
                       calibrated_map, refine_focal, run_pgo, vertical_scale=False,
                       allow_partial=True, recover=None):
    """Run the entire geometric back end without access to any evaluation poses."""
    if calibrated_map and vertical_scale:
        raise ValueError("The legacy camera-only height correction conflicts with calibrated mapping")
    count = len(frame_ids)
    raw = chain
    calibration = None
    if calibrated_map:
        chain, calibration = prepare_calibrated_chain(
            raw, origin, refine_focal=refine_focal, allow_partial=allow_partial, recover=recover)
        print(f"[CalibratedMap] {calibration['reason']} "
              f"segments={calibration['calibrated_segments']}/{calibration['total_segments']} "
              f"camera_recovery={len(calibration.get('recovered_segments', []))} "
              f"observed_frames={calibration['observed_frames']}", flush=True)
    transforms = [s.transform for s in chain.summaries]
    before = assemble_trajectory(chain, transforms, count)
    stats = vertical_stats = None
    if run_pgo:
        transforms, stats = refine_transforms_with_pgo(chain, origin_enu=origin, cfg=pgo_config)
    after = assemble_trajectory(chain, transforms, count)
    final = after.copy()
    if calibration and calibration["fully_applied"]:
        export_calibrated_map(output_dir, raw, chain, transforms, final, calibration, frame_ids)
        print(f"[CalibratedMap] held-out matches {calibration['held_out']}", flush=True)
    elif calibration:
        print("[CalibratedMap] map export skipped because calibration covered only "
              f"{calibration['calibrated_segments']}/{calibration['total_segments']} segments",
              flush=True)
    if vertical_scale:
        final, vertical_stats = apply_vertical_scale_propagation(
            chain, transforms, final, first_camera_z=float(origin[2]))
    report = {"pgo_config": asdict(pgo_config), "pgo_stats": stats,
              "calibrated_map": calibration, "vertical_scale_propagation": vertical_stats,
              "segments": len(raw.summaries), "fallback_count": raw.fallback_count}
    return before, after, final, report
