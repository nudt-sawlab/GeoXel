#!/usr/bin/env python3
"""Evaluate public GeoXel on AirZoo-real RGB sequences and GPS trajectories.

Only the selected first GPS pose initializes inference. Remaining GPS poses
are used after inference for first-pose translation-only evaluation (no scale
or rotation fitting). No private evaluator is imported.
"""

from __future__ import annotations

import argparse
import csv
import errno
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from geoxel.evaluation import aligned_road_mask, make_config

DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets" / "airzoo_real"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--sequence", default="biandian/06-08")
    p.add_argument("--list-sequences", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "ckpt/checkpoints.pth")
    p.add_argument("--output", type=Path)
    p.add_argument("--dom", type=Path)
    p.add_argument("--dem", type=Path)
    p.add_argument("--road-mask", type=Path, help="georeferenced mask; reprojected to the DOM grid")
    p.add_argument("--disable-road-mask", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--start-frame", type=int, default=0, help="minimum original RGB frame ID")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--num-frames", type=int, default=200, help="0 selects all remaining RGB frames")
    p.add_argument("--segment-length", type=int, default=32)
    p.add_argument("--overlap", type=int, default=8)
    p.add_argument("--anchor-stride", type=int, default=1)
    p.add_argument("--ttt-steps", type=int, default=15)
    p.add_argument("--ttt-lr", type=float, default=1e-4)
    p.add_argument("--ttt-layers", default="17,23")
    p.add_argument("--roma-variant", choices=("full", "tiny"), default="full")
    p.add_argument("--disable-roma", action="store_true", help="diagnostic run without map matching")
    p.add_argument("--no-post-pgo", action="store_true")
    p.add_argument("--save-matches", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fx", type=float, default=650.0, help="focal length in original RGB pixels")
    p.add_argument("--fy", type=float, default=650.0)
    p.add_argument("--cx", type=float, default=504.0)
    p.add_argument("--cy", type=float, default=378.0)
    p.add_argument("--dry-run", action="store_true", help="check selection/maps without loading model")
    return p


def load_sequence(data_root: Path, sequence: str):
    # Also accept the original evaluator's site__date notation.
    parts = Path(sequence.replace("__", "/")).parts
    if len(parts) != 2 or any(part in {".", "..", "/"} for part in parts):
        raise ValueError("sequence must be site/date, for example biandian/06-08")
    seq_dir = data_root.joinpath(*parts)
    time_file = seq_dir / "poses/times/time.txt"
    image_dir = seq_dir / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)
    rows = []
    frame_id = 0
    for line_number, line in enumerate(time_file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 7:
            raise ValueError(f"expected filename lon lat alt roll pitch heading at {time_file}:{line_number}")
        values = list(map(float, fields[1:]))
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite GPS/rotation at {time_file}:{line_number}")
        if not (-180 <= values[0] <= 180 and -90 <= values[1] <= 90):
            raise ValueError(f"invalid lon/lat at {time_file}:{line_number}")
        image = image_dir / f"{frame_id}_0.png"
        if image.is_file():
            rows.append(dict(frame_id=frame_id, image=image, original_name=fields[0],
                             **dict(zip(("lon", "lat", "alt", "roll", "pitch", "heading"), values))))
        # A missing image must not shift subsequent GPS-to-image associations.
        frame_id += 1
    return time_file, rows


def select_rows(rows, start_frame, stride, num_frames):
    if start_frame < 0 or stride < 1 or num_frames < 0:
        raise ValueError("start-frame/num-frames must be >= 0 and stride must be >= 1")
    selected = [row for row in rows if row["frame_id"] >= start_frame][::stride]
    if num_frames:
        selected = selected[:num_frames]
    if not selected:
        raise ValueError("no RGB frames selected")
    return selected


def first_rotation(row):
    """AirZoo-real camera-to-ENU convention used by the original evaluator.

    Zero pitch is nadir (camera x=East, y=South, z=Down). Oblique images
    use negative absolute pitch and a 180-degree image-plane compensation.
    """
    import numpy as np

    heading, pitch, roll = np.radians([row["heading"], row["pitch"], row["roll"]])
    oblique = abs(pitch) > 1e-8
    ch, sh = np.cos(-heading), np.sin(-heading)
    cp, sp = np.cos(-abs(pitch)), np.sin(-abs(pitch))
    cr, sr = np.cos(roll + (np.pi if oblique else 0)), np.sin(roll + (np.pi if oblique else 0))
    rz_world = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
    rx_camera = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz_camera = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return (rz_world @ np.diag([1, -1, -1]) @ rx_camera @ rz_camera).astype(np.float32)


def validate_maps(dom_path, dem_path, road_path, selected):
    import rasterio
    from pyproj import Transformer

    with rasterio.open(dom_path) as dom, rasterio.open(dem_path) as dem:
        if dom.crs is None or dem.crs is None or dom.crs != dem.crs:
            raise ValueError("the public map query requires DOM and DEM with the same declared CRS")
        for name, src in (("DOM", dom), ("DEM", dem)):
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            xs, ys = transformer.transform([r["lon"] for r in selected], [r["lat"] for r in selected])
            b = src.bounds
            inside = [b.left <= x < b.right and b.bottom < y <= b.top for x, y in zip(xs, ys)]
            print(f"{name} camera-position coverage: {sum(inside)}/{len(selected)} ({sum(inside)/len(selected):.1%})", flush=True)
            if not inside[0]:
                raise ValueError(f"first selected GPS position is outside {name}")
            if not all(inside):
                print(f"WARNING: {name} does not cover all selected GPS positions.", flush=True)
        if road_path:
            with rasterio.open(road_path) as road:
                if road.crs is None:
                    raise ValueError("road mask must declare a CRS")
                print(f"Road mask: {road_path}; alignment to DOM checked during loading", flush=True)


def load_frame(path):
    from streamvggt.utils.load_fn import load_and_preprocess_images

    for attempt in range(6):
        try:
            # Keep the loader batch dimension [1, 3, H, W]. GeoV3 adds a
            # sequence dimension before the aggregator, producing [1, 1, 3, H, W].
            image = load_and_preprocess_images([str(path)], mode="crop")
            if image.ndim != 4 or image.shape[0] != 1:
                raise ValueError(f"expected one preprocessed image [1, 3, H, W], got {tuple(image.shape)}")
            return {"img": image}
        except BlockingIOError as exc:
            if exc.errno != errno.EAGAIN or attempt == 5:
                raise
            delay = min(8, 0.5 * 2**attempt)
            print(f"Image read retry {attempt + 1}/5: {path.name}, waiting {delay}s", flush=True)
            time.sleep(delay)


def evaluate(trajectory, rows, origin):
    import numpy as np
    from geoxel.geo import geodetic_to_enu

    gps = np.array([[r["lon"], r["lat"], r["alt"]] for r in rows], dtype=np.float64)
    gt = geodetic_to_enu(gps[:, 0], gps[:, 1], gps[:, 2], origin)
    pred = np.asarray(trajectory, dtype=np.float64)
    if pred.shape != gt.shape or not np.isfinite(pred).all():
        raise ValueError(f"invalid trajectory: {pred.shape}; expected finite {gt.shape}")
    aligned = pred - pred[0] + gt[0]
    error = aligned - gt
    metrics = dict(
        alignment_protocol="first_pose_translation_only_no_scale",
        ate_rmse_m=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        xy_rmse_m=float(np.sqrt(np.mean(np.sum(error[:, :2]**2, axis=1)))),
        z_rmse_m=float(np.sqrt(np.mean(error[:, 2]**2))),
        last_frame_xy_err_m=float(np.linalg.norm(error[-1, :2])),
        last_frame_z_err_m=float(error[-1, 2]),
    )
    return metrics, gt, aligned, error


def json_value(value):
    import numpy as np
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value)}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = args.data_root.expanduser().resolve()
    if args.list_sequences:
        for path in sorted(root.glob("*/*/poses/times/time.txt")):
            seq = path.parents[2]
            if (seq / "images").is_dir():
                print(seq.relative_to(root).as_posix())
        return
    args.sequence = args.sequence.replace("__", "/")
    args.ttt_layers = [int(item.strip()) for item in args.ttt_layers.split(",")]
    if (not args.ttt_layers or len(set(args.ttt_layers)) != len(args.ttt_layers)
            or any(layer not in (4, 11, 17, 23) for layer in args.ttt_layers)):
        raise ValueError("ttt-layers must be unique DPT layer indices from 4,11,17,23")
    if not 0 <= args.overlap < args.segment_length or args.anchor_stride < 1:
        raise ValueError("require 0 <= overlap < segment-length and anchor-stride >= 1")
    if args.ttt_steps < 1 or not 0 < args.ttt_lr < math.inf:
        raise ValueError("ttt-steps and ttt-lr must be positive")
    if not all(math.isfinite(v) for v in (args.fx, args.fy, args.cx, args.cy)) or min(args.fx, args.fy) <= 0:
        raise ValueError("intrinsics must be finite with positive focal lengths")
    time_file, rows = load_sequence(root, args.sequence)
    selected = select_rows(rows, args.start_frame, args.stride, args.num_frames)
    dom_path = (args.dom or root / "dom/allfeicuiwan/DOM.tif").expanduser().resolve()
    dem_path = (args.dem or root / "dom/allfeicuiwan/DEM/allfeicuiwan.tif").expanduser().resolve()
    road_path = args.road_mask or dom_path.parent / "road_mask.tif"
    road_path = None if args.disable_road_mask else road_path.expanduser().resolve()
    if road_path and not road_path.is_file():
        if args.road_mask:
            raise FileNotFoundError(road_path)
        road_path = None
    checkpoint = args.checkpoint.expanduser().resolve()
    origin = tuple(selected[0][key] for key in ("lon", "lat", "alt"))
    print(f"Sequence: {args.sequence}; selected RGB frames: {len(selected)}; stride: {args.stride}", flush=True)
    print(f"Frame IDs: {selected[0]['frame_id']} .. {selected[-1]['frame_id']}; ENU origin: {origin}", flush=True)
    print(f"DOM: {dom_path}\nDEM: {dem_path}\nCheckpoint: {checkpoint}", flush=True)
    validate_maps(dom_path, dem_path, road_path, selected)
    if args.dry_run:
        print(f"Checkpoint exists: {checkpoint.is_file()}; dry run complete (no inference)", flush=True)
        return
    if not checkpoint.is_file():
        raise FileNotFoundError(f"provide --checkpoint: {checkpoint}")

    import numpy as np
    import torch
    from geoxel.geo import load_geospatial_maps
    from geoxel.inference import load_checkpoint
    from streamvggt.geo_v3 import PGOConfig, assemble_trajectory, refine_transforms_with_pgo
    from streamvggt.models.streamvggt import StreamVGGT
    from streamvggt.utils.dom_matching import load_roma

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this Python process")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    output = (args.output or PROJECT_ROOT / "outputs" / f"airzoo_real_{args.sequence.replace('/', '_')}").expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output is not empty; choose a new --output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = make_config(args)
    pgo_cfg = PGOConfig(w_point_xy=0.5, w_point_z=0.0, max_iter=200, verbose=False)
    config = dict(arguments=vars(args), origin_lon_lat_alt=origin,
                  frame_ids=[r["frame_id"] for r in selected],
                  frame_names=[r["image"].name for r in selected], source_time_file=time_file,
                  dom=dom_path, dem=dem_path, road_mask=road_path,
                  geo_v3_config=asdict(cfg), pgo_config=asdict(pgo_cfg),
                  inference_pose_prior="first selected GPS position and orientation only",
                  intrinsics_note="650px focal length for 1008x756 RGB, as in original AirZoo-real evaluator")
    (output / "config.json").write_text(json.dumps(config, indent=2, default=json_value) + "\n")
    # Load RGB frames directly, in numeric order; no dataset copies or deletions.
    frames = []
    for i, row in enumerate(selected):
        frames.append(load_frame(row["image"]))
        if i == 0 or (i + 1) % 50 == 0:
            print(f"Loaded RGB {i + 1}/{len(selected)}", flush=True)
    paths = [str(row["image"]) for row in selected]
    road_aligned = aligned_road_mask(road_path, dom_path, output)
    maps = load_geospatial_maps(dom_path, dem_path, origin, road_mask_path=road_aligned)
    try:
        model = StreamVGGT()
        checkpoint_info = load_checkpoint(model, checkpoint, device, strict=True)
        roma = None if args.disable_roma else load_roma(device=str(device), variant=args.roma_variant)
        intrinsic = np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]], dtype=np.float64)
        dtype = (torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8
                 else torch.float16) if device.type == "cuda" else torch.float32
        start = time.perf_counter()
        result = model.inference_with_geo_v3(
            frames=[{**f, "img": f["img"].to(device)} for f in frames],
            dom_image=maps.dom_image, project_fn=maps.project_fn,
            anchor_world_xyz=torch.zeros(3, device=device), get_world_xyz_fn=None,
            image_paths=paths, inv_project_fn=maps.inv_project_fn, geo_elev=maps.geo_elev,
            dom_transform=maps.dom_transform, roma_model=roma,
            save_vis_dir=str(output / "matches") if args.save_matches else None,
            geo_v3_config=cfg, heading_fn=None, gt_first_frame_rotation=first_rotation(selected[0]),
            geo_v3_metadata={"dataset": "airzoo_real", "airzoo_intrinsics": {(756, 1008): intrinsic},
                             "airzoo_default_intrinsic": intrinsic, "airzoo_use_gnss_crop_center": False,
                             "original_frame_indices": [r["frame_id"] for r in selected]},
            dtype=dtype,
        )
        trajectory_before = np.asarray(result.geo_v3_trajectory, dtype=np.float32)
        trajectory, pgo_stats = trajectory_before, None
        if not args.no_post_pgo:
            transforms, pgo_stats = refine_transforms_with_pgo(result.geo_v3_chain, origin_enu=np.zeros(3), cfg=pgo_cfg)
            trajectory = np.asarray(assemble_trajectory(result.geo_v3_chain, transforms, len(selected)), dtype=np.float32)
        elapsed = time.perf_counter() - start
    finally:
        maps.geo_elev.close()

    metrics, gt, aligned, error = evaluate(trajectory, selected, origin)
    np.save(output / "trajectory_enu.npy", trajectory)
    np.save(output / "trajectory_before_pgo.npy", trajectory_before)
    np.save(output / "gps_enu.npy", gt)
    metadata = {**config, "dataset": "AirZoo-real", "sequence": args.sequence,
                "num_frames": len(selected), "checkpoint_load": checkpoint_info,
                "evaluation": metrics, "post_pgo": not args.no_post_pgo,
                "pgo_stats": pgo_stats, "inference_and_pgo_seconds": elapsed}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=json_value) + "\n")
    with (output / "per_frame_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_id", "image", "gt_e", "gt_n", "gt_u", "pred_e", "pred_n", "pred_u", "error_3d_m", "error_xy_m", "error_z_m"])
        for i, row in enumerate(selected):
            writer.writerow([row["frame_id"], row["image"].name, *gt[i], *aligned[i],
                             np.linalg.norm(error[i]), np.linalg.norm(error[i, :2]), error[i, 2]])
    print(f"[EvalProtocol] first-pose translation only, no scale | "
          f"ATE={metrics['ate_rmse_m']:.3f} m  XY={metrics['xy_rmse_m']:.3f} m  "
          f"Z={metrics['z_rmse_m']:.3f} m  last XY={metrics['last_frame_xy_err_m']:.3f} m", flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
