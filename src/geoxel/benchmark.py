"""Evaluate a public GeoXel dataset and report per-sequence and pooled errors."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import pickle
import random
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .benchmark_data import (discover_variants, load_variant_rows, syncity_sequence,
                             uavd4l_sequence, uavscenes_sequence)
from .evaluation import run_sequence
from .inference import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {"uavscenes": (200, 5), "syncity-6": (200, 1), "uavd4l": (0, 1)}
METRICS = ("ate_rmse_m", "xy_rmse_m", "z_rmse_m")
PROTOCOL = "first_pose_translation_only_no_scale"


def parse_args(argv):
    if not argv or argv[0] not in DEFAULTS:
        raise SystemExit("Usage: python -m geoxel.benchmark {uavscenes,syncity-6,uavd4l} [options]")
    dataset = argv[0]
    start, stride = DEFAULTS[dataset]
    p = argparse.ArgumentParser(prog=f"bash scripts/eval_{dataset.replace('-', '')}.sh",
                                description=f"Evaluate {dataset} trajectories in ENU metres.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets" / dataset,
                   help="dataset directory")
    if dataset == "uavd4l":
        p.add_argument("--map-root", type=Path, help="directory containing allfeicuiwan/ (default DATA_ROOT/dom)")
    p.add_argument("--checkpoint", type=Path, default=os.getenv("CHECKPOINT") or ROOT / "ckpt/checkpoints.pth",
                   help="StreamVGGT checkpoint")
    p.add_argument("--output-root", type=Path, default=os.getenv("OUTPUT_ROOT") or None,
                   help="empty destination, otherwise outputs/<dataset>_<timestamp>")
    p.add_argument("--device", default=os.getenv("DEVICE", "cuda:0"), help="PyTorch device")
    p.add_argument("--sequence", action="append", help="exact sequence or variant name, repeatable")
    p.add_argument("--start-frame", type=int, default=os.getenv("START_FRAME", start),
                   help="first row index for UAVScenes or minimum frame ID for the other datasets")
    p.add_argument("--stride", type=int, default=os.getenv("STRIDE", stride), help="frame sampling period")
    p.add_argument("--num-frames", type=int, default=os.getenv("NUM_FRAMES", 0),
                   help="maximum frames per sequence, 0 selects all remaining")
    p.add_argument("--segment-length", type=int, default=32)
    p.add_argument("--overlap", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibrated-map", action=argparse.BooleanOptionalAction, default=True,
                   help="refine poses and depths from map correspondences")
    p.add_argument("--refine-focal", action=argparse.BooleanOptionalAction, default=True,
                   help="estimate a shared focal factor from the initial pose")
    if dataset == "syncity-6":
        p.add_argument("--nadir-recovery", action=argparse.BooleanOptionalAction, default=True,
                       help="use image motion and DOM correlation during extended map outages")
    p.add_argument("--no-post-pgo", action="store_true")
    p.add_argument("--save-pgo-bundle", action="store_true", help="save sparse inputs for CPU replay")
    p.add_argument("--export-calibrated-depth", action="store_true", help="save dense metric depth")
    p.add_argument("--save-matches", action="store_true")
    p.add_argument("--dry-run", action="store_true", default=os.getenv("DRY_RUN") == "1",
                   help="list selected frames without loading weights or writing results")
    p.set_defaults(dataset=dataset, anchor_stride=1, ttt_steps=15, ttt_lr=1e-4, ttt_layers=[17, 23],
                   roma_variant="full", disable_roma=False, vertical_scale_propagation=False,
                   pgo_camera_agl_weight=0., pgo_dom_z_weight=1., pgo_fix_map_xy=False)
    args = p.parse_args(argv[1:])
    args.pgo_fix_rotation = args.pgo_fix_scale = args.calibrated_map
    if args.start_frame < 0 or args.stride < 1 or args.num_frames < 0:
        p.error("require start-frame >= 0, stride >= 1, num-frames >= 0")
    if not 0 <= args.overlap < args.segment_length:
        p.error("require 0 <= overlap < segment-length")
    if args.export_calibrated_depth and not args.calibrated_map:
        p.error("--export-calibrated-depth requires --calibrated-map")
    args.data_root = args.data_root.expanduser()
    args.checkpoint = args.checkpoint.expanduser()
    if dataset == "uavd4l":
        args.map_root = (args.map_root or args.data_root / "dom").expanduser()
    if not args.data_root.is_dir():
        p.error(f"missing {args.data_root}. See datasets/README.md or use --data-root.")
    if not args.dry_run and not args.checkpoint.is_file():
        p.error(f"missing checkpoint {args.checkpoint}. Use --checkpoint.")
    return args


def discover(args):
    root = args.data_root
    if args.dataset == "syncity-6":
        # Treat each appearance variant as one independent reconstruction.
        names = [v.relative_to(root).as_posix() for _, v in discover_variants(root)]
    elif args.dataset == "uavd4l":
        names = [f"feicuiwan_sim_seq{i}_1fps" for i in range(1, 8)]
    else:
        names = sorted(p.name for p in (root / "images").glob("interval1_*") if p.is_dir())
    if not names:
        raise SystemExit(f"No {args.dataset} sequences found under {root}")
    if not args.sequence:
        return names
    selected = []
    for requested in args.sequence:
        matches = [n for n in names if requested in (n, Path(n).name)]
        if len(matches) != 1:
            raise SystemExit(f"Expected one match for {requested!r}, found {len(matches)}")
        if matches[0] not in selected:
            selected.append(matches[0])
    return selected


def prepare(args, name):
    root = args.data_root
    selection = args.start_frame, args.stride, args.num_frames
    if args.dataset == "uavscenes":
        data = uavscenes_sequence(root, name, *selection)
    elif args.dataset == "syncity-6":
        variant = root / name
        rows, _, poses = load_variant_rows(variant.parent, variant, *selection)
        data = syncity_sequence(variant.parent, variant, rows, poses)
    else:
        data = uavd4l_sequence(root, name, *selection, args.map_root)
    for path in data.maps.values():
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"missing map input {path}")
    if (not np.isfinite(data.intrinsic).all() or min(data.intrinsic[0, 0], data.intrinsic[1, 1]) <= 0
            or not np.isfinite(data.rotation).all()):
        raise ValueError("Invalid camera calibration or first rotation")
    return data


def summarize(results):
    completed = [r for r in results if r["status"] == "complete"]
    total = sum(r["num_frames"] for r in completed)
    summary = {"alignment_protocol": PROTOCOL, "counts": dict(Counter(r["status"] for r in results)),
               "evaluated_frames": total, "sequence_mean": {}, "pooled": {}, "results": results}
    if completed:
        for key in METRICS:
            summary["sequence_mean"][key] = math.fsum(r[key] for r in completed) / len(completed)
            squared = math.fsum(r["num_frames"] * r[key] ** 2 for r in completed)
            summary["pooled"][key] = math.sqrt(squared / total)
    return summary


def write_summary(output, dataset, results):
    """Replace each snapshot only after the complete file has been written."""
    summary = {"dataset": dataset, **summarize(results)}
    temp = output / "summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output / "summary.json")
    fields = ["sequence", "status", "num_frames", *METRICS, "last_frame_xy_err_m",
              "segments", "fallback_count", "calibration_applied", "calibration_reason",
              "calibration_fully_applied", "calibration_supported_segments",
              "calibration_total_segments", "calibration_unsupported_segments",
              "calibration_observed_frames", "calibration_rejected_frames",
              "camera_recovered_segments", "pgo_success", "error"]
    temp = output / "summary.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
        for kind in ("sequence_mean", "pooled"):
            if summary[kind]:
                writer.writerow(dict(sequence=kind, status="aggregate",
                                     num_frames=summary["evaluated_frames"], **summary[kind]))
    temp.replace(output / "summary.csv")
    return summary


def load_models(args):
    from streamvggt.models.streamvggt import StreamVGGT
    from streamvggt.utils.dom_matching import load_roma

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --dry-run to check the selection without inference.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = torch.float32
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = StreamVGGT()
    load_checkpoint(model, args.checkpoint, device, strict=True)
    roma = load_roma(device=str(device), variant=args.roma_variant)
    return model, device, dtype, roma


def format_metrics(metrics):
    return "ATE={:.3f} m  XY={:.3f} m  Z={:.3f} m".format(*(metrics[k] for k in METRICS))


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    names = discover(args)
    entries = [dict(sequence=name, status="pending") for name in names]
    print(f"{args.dataset} | {len(names)} selected | start={args.start_frame} "
          f"stride={args.stride} limit={args.num_frames} (0=all)")
    ready = []
    for entry in entries:
        name = entry["sequence"]
        try:
            data = prepare(args, name)
        except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            entry.update(status="skipped", error=str(exc))
            print(f"[SKIP] {name} | {exc}")
            continue
        entry.update(num_frames=len(data.paths))
        ready.append((entry, data))
        print(f"[SELECT] {name} | {len(data.paths)} frames | {data.paths[0].name} .. {data.paths[-1].name}")
    print(f"Ready {len(ready)}/{len(names)} | selected frames {sum(len(d.paths) for _, d in ready)}")
    if args.dry_run:
        return int(not ready)
    output = (args.output_root or ROOT / "outputs" /
              f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}").expanduser()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Choose an empty --output-root to preserve existing results: {output}")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Results: {output}")
    (output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    write_summary(output, args.dataset, entries)
    if not ready:
        return 1
    try:
        models = load_models(args)
    except Exception as exc:
        for entry, _ in ready:
            entry.update(status="failed", error=f"Model initialization failed: {exc}")
        write_summary(output, args.dataset, entries)
        raise
    for i, (entry, data) in enumerate(ready, 1):
        name = entry["sequence"]
        print(f"\n[{i}/{len(ready)}] {name}")
        try:
            metadata = run_sequence(*models, data, output / name, args, args.ttt_layers)
            metrics = metadata["evaluation"]
            if metrics["alignment_protocol"] != PROTOCOL or not all(math.isfinite(metrics[k]) for k in METRICS):
                raise ValueError("Missing finite first-pose translation-only metrics")
            calibration = metadata.get("calibrated_map") or {}
            rejected = calibration.get("rejected") or {}
            unsupported = calibration.get("unsupported_segments") or []
            entry.update(status="complete", **{k: metrics[k] for k in METRICS},
                         last_frame_xy_err_m=metrics["last_frame_xy_err_m"],
                         segments=metadata["segments"], fallback_count=metadata["fallback_count"],
                         calibration_applied=calibration.get("applied"),
                         calibration_reason=calibration.get("reason"),
                         calibration_fully_applied=calibration.get("fully_applied"),
                         calibration_supported_segments=calibration.get("calibrated_segments"),
                         calibration_total_segments=calibration.get("total_segments"),
                         calibration_unsupported_segments=len(unsupported) if calibration else None,
                         calibration_observed_frames=calibration.get("observed_frames"),
                         calibration_rejected_frames=sum(rejected.values()) if calibration else None,
                         camera_recovered_segments=(len(calibration.get("recovered_segments", []))
                                                    if calibration else None),
                         pgo_success=(metadata.get("pgo_stats") or {}).get("solve_success"))
            print(f"[RESULT] {name} | {format_metrics(metrics)}")
        except Exception as exc:
            entry.update(status="failed", error=str(exc))
            traceback.print_exc()
        summary = write_summary(output, args.dataset, entries)
        gc.collect()
        if models[1].type == "cuda":
            torch.cuda.empty_cache()
    print(f"\n{summary['counts']} | {summary['evaluated_frames']} evaluated frames")
    for kind in ("sequence_mean", "pooled"):
        if summary[kind]:
            print(f"{kind} | {format_metrics(summary[kind])}")
    print(f"Summary: {output / 'summary.csv'} and {output / 'summary.json'}")
    return int(bool(summary["counts"].get("failed")))


if __name__ == "__main__":
    raise SystemExit(main())
