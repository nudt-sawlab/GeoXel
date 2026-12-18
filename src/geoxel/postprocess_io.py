"""Compact CPU replay bundles for PGO and camera-height diagnostics.

Only local trajectories, transforms, sparse constraints and visual ground
samples are included. Network states and dense reconstruction arrays are not
needed. Arrays are stored without pickle; dictionary key types are preserved.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

_META_KEYS = (
    "road_pts_model", "road_dem_z_enu", "camera_z_pts_model", "camera_z_target_enu",
    "dom_pts_model", "dom_pts_enu", "dom_point_camera_targets_enu",
    "ground_ray_centers_model", "ground_ray_dirs_model", "ground_ray_targets_enu",
    "dom_point_edge_stats", "point_bootstrap_attempt", "point_bootstrap_primary",
    "transform_source", "map_registration_accepted", "dem_z_direct_stats",
    "camera_z_correct_stats", "camera_z_sample_source", "dem_z_sample_source",
    "visual_ground_points_model_by_frame", "visual_ground_dem_z_by_frame",
    "visual_ground_source_by_frame",
    "calibrated_frames",
)


def save_pgo_bundle(path, chain, extra=None):
    arrays = {}

    def encode(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("object arrays are not supported in PGO bundles")
            key = f"a{len(arrays)}"
            arrays[key] = value
            return {"array": key}
        if isinstance(value, np.generic):
            return encode(value.item())
        if isinstance(value, dict):
            return {"mapping": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise TypeError(f"unsupported PGO bundle value: {type(value).__name__}")

    summaries = []
    for summary in chain.summaries:
        t = summary.transform
        if t is None:
            raise ValueError("cannot replay a segment without a transform")
        meta = summary.metadata or {}
        summaries.append({
            "segment_id": int(summary.segment_id), "start_frame": int(summary.start_frame),
            "end_frame": int(summary.end_frame), "last_frame_idx": int(summary.last_frame_idx),
            "trajectory_local": summary.trajectory_local,
            "overlap_dom_targets_enu": summary.overlap_dom_targets_enu,
            "metadata": {key: meta[key] for key in _META_KEYS if key in meta},
            "transform": {key: getattr(t, key) for key in ("R", "s", "t", "anchor_world_xyz")},
        })
    payload = {"summaries": summaries, "extra": extra or {}}
    manifest = {"format": "geoxel_pgo_v1", "payload": encode(payload)}
    arrays["manifest"] = np.asarray(json.dumps(manifest))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_pgo_bundle(path):
    import torch
    from streamvggt.geo_v3.canonicalization import LocalModelTransform
    from streamvggt.geo_v3.state import GlobalChainState, SegmentSummary

    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"].item()))
        if manifest.get("format") != "geoxel_pgo_v1":
            raise ValueError("unsupported PGO bundle format")

        def decode(value):
            if isinstance(value, dict) and "array" in value:
                return archive[value["array"]].copy()
            if isinstance(value, dict) and "mapping" in value:
                return {decode(k): decode(v) for k, v in value["mapping"]}
            if isinstance(value, list):
                return [decode(v) for v in value]
            return value

        payload = decode(manifest["payload"])
    chain = GlobalChainState()
    for fields in payload["summaries"]:
        transform = LocalModelTransform(**{
            key: torch.as_tensor(value, dtype=torch.float64, device="cpu")
            for key, value in fields.pop("transform").items()
        })
        summary = SegmentSummary(transform=transform, **fields)
        chain.summaries.append(summary)
        chain.trajectories.append(summary.trajectory_local)
        chain.transforms.append(transform)
    return chain, payload["extra"]
