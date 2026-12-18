"""Camera initialization and frame selection shared by the public evaluators."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class SequenceData:
    dataset: str
    sequence: str
    variant: str
    rows: list[dict]
    paths: list[Path]
    rotation: np.ndarray
    intrinsic: np.ndarray
    image_hw: tuple[int, int]
    maps: dict[str, Path | None]


def _parse_pose_file(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.split()
            if len(fields) < 7:
                continue
            try:
                lon, lat, alt = (float(value) for value in fields[1:4])
            except ValueError as exc:
                raise ValueError(f"invalid GPS values at {path}:{line_number}") from exc
            if not all(map(math.isfinite, (lon, lat, alt))):
                raise ValueError(f"non-finite GPS values at {path}:{line_number}")
            rows.append({"image": fields[0], "lon": lon, "lat": lat, "alt": alt})
    if not rows:
        raise ValueError(f"no pose rows found in {path}")
    return rows


def select_uavscenes_frames(cam_dir: Path, pose_path: Path, start_frame: int, stride: int, num_frames: int):
    if not cam_dir.is_dir():
        raise FileNotFoundError(f"camera image directory not found: {cam_dir}")
    rows = _parse_pose_file(pose_path)
    available = set(os.listdir(cam_dir))
    rows = [row for row in rows if row["image"] in available]
    if not rows:
        raise ValueError(f"no pose-listed images found in {cam_dir}")
    if start_frame < 0 or stride < 1 or num_frames < 0:
        raise ValueError("start-frame and num-frames must be >= 0; stride must be >= 1")

    rows = rows[start_frame::stride]
    if num_frames > 0:
        rows = rows[:num_frames]
    if not rows:
        raise ValueError(
            f"no frames selected (start_frame={start_frame}, stride={stride}, cam_dir={cam_dir})"
        )
    return [cam_dir / row["image"] for row in rows], rows


def discover_variants(root: Path):
    """Find variant directories with the exact zero-pitch field in name."""
    variants = []
    for region_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for sequence_dir in sorted(p for p in region_dir.iterdir() if p.is_dir()):
            for variant_dir in sorted(p for p in sequence_dir.iterdir() if p.is_dir()):
                fields = variant_dir.name.split("@")
                if len(fields) >= 4 and fields[2] == "0":
                    variants.append((sequence_dir, variant_dir))
    return variants


def load_variant_rows(sequence_dir: Path, variant_dir: Path, start_frame: int,
                      stride: int, num_frames: int):
    txt_path = variant_dir.with_suffix(".txt")
    npy_path = variant_dir.with_suffix(".npy")
    rows = []
    for line_number, line in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 7:
            continue
        try:
            frame_id = int(Path(fields[0]).stem)
            lon, lat, alt, roll, pitch, yaw = map(float, fields[1:7])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid pose row at {txt_path}:{line_number}") from exc
        if not all(math.isfinite(value) for value in (lon, lat, alt, roll, pitch, yaw)):
            raise ValueError(f"non-finite pose row at {txt_path}:{line_number}")
        rows.append({"frame_id": frame_id, "lon": lon, "lat": lat, "alt": alt,
                     "roll": roll, "pitch": pitch, "yaw": yaw})
    rows.sort(key=lambda item: item["frame_id"])
    rows = [row for row in rows if row["frame_id"] >= start_frame][::stride]
    available = set(os.listdir(variant_dir))
    rows = [row for row in rows if f"{row['frame_id']}_0.png" in available]
    if num_frames > 0:
        rows = rows[:num_frames]
    if not rows:
        raise ValueError(f"no frames selected from {variant_dir}")
    return rows, txt_path, npy_path


def map_paths(sequence_dir: Path):
    dom_dir = sequence_dir / f"{sequence_dir.name}_DOM"
    return {
        "dom": dom_dir / "dom.tif",
        "dem": dom_dir / "dem.tif",
        "building_mask": dom_dir / "building_mask.tif",
        "road_mask": dom_dir / "road_mask.tif",
    }


def ecef_to_enu_rotation(lon_deg: float, lat_deg: float):
    lon, lat = np.radians([lon_deg, lat_deg])
    sl, cl = np.sin(lon), np.cos(lon)
    sp, cp = np.sin(lat), np.cos(lat)
    return np.asarray([[-sl, cl, 0.0],
                       [-sp * cl, -sp * sl, cp],
                       [cp * cl, cp * sl, sp]], dtype=np.float64)


def syncity_sequence(sequence_dir, variant_dir, rows, pose_npy):
    """Use only the initial camera-to-ECEF pose for this AirZoo variant."""
    origin = (rows[0]["lon"], rows[0]["lat"], rows[0]["alt"])
    extrinsics = np.load(pose_npy, allow_pickle=True).item()
    if not isinstance(extrinsics, dict):
        raise ValueError(f"Expected an ECEF pose dictionary in {pose_npy}")
    image_paths = [variant_dir / f"{row['frame_id']}_0.png" for row in rows]
    first_id = rows[0]["frame_id"]
    first_pose = np.asarray(extrinsics.get(str(first_id), extrinsics.get(first_id)), dtype=np.float64)
    if first_pose.shape != (4, 4) or not np.isfinite(first_pose).all():
        raise ValueError(f"missing/invalid initial ECEF camera pose for frame {first_id} in {pose_npy}")
    gt_first_rotation = (ecef_to_enu_rotation(origin[0], origin[1]) @ first_pose[:3, :3]).astype(np.float32)
    del extrinsics

    with Image.open(image_paths[0]) as image:
        width, height = image.size
    if (height, width) == (1080, 1920):
        focal = 2317.6
    else:
        focal = 1931.7
    intrinsic = np.asarray([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)

    files = map_paths(sequence_dir)
    return SequenceData("AirZoo synthetic", f"{sequence_dir.parent.name}/{sequence_dir.name}",
                        variant_dir.name, rows, image_paths, gt_first_rotation, intrinsic,
                        (height, width), files)


def uavscenes_sequence(root, name, start, stride, limit):
    from streamvggt.utils.uavscene_pose import sampleinfo_c2w_rotation

    directory = root / "images" / name
    paths, rows = select_uavscenes_frames(
        directory / "interval1_CAM", root / "poses" / f"{name}.txt", start, stride, limit)
    for row in rows:
        row["frame_id"] = row["image"]
    info_file = directory / "sampleinfos_interpolated.json"
    info = json.loads(info_file.read_text(encoding="utf-8"))
    records = info.values() if isinstance(info, dict) else info
    first = next((r for r in records if r.get("OriginalImageName") == paths[0].name), None)
    if first is None:
        raise ValueError(f"Missing {paths[0].name} in {info_file}")
    intrinsic = np.asarray(first["P3x3"], dtype=float).reshape(3, 3)
    rotation = sampleinfo_c2w_rotation(first).astype(np.float32)
    with Image.open(paths[0]) as image:
        hw = (image.height, image.width)
    files = {key: directory / "interval1_DOM" / f"{key}.tif"
             for key in ("dom", "dem", "building_mask", "road_mask")}
    return SequenceData("UAVScenes", name, name, rows, paths, rotation, intrinsic, hw, files)


def uavd4l_rotation(row):
    """Feicuiwan render angles in degrees, converted to OpenCV camera-to-ENU.

    At zero yaw and tilt the image axes point east and south. Positive yaw
    turns the image x axis toward north. The pose sidecars store a different
    camera basis, so use the render angles from the text file.
    """
    from scipy.spatial.transform import Rotation

    yaw, pitch, roll = (row[k] for k in ("yaw", "pitch", "roll"))
    rotation = Rotation.from_euler("ZXY", [yaw, pitch, roll], degrees=True).as_matrix()
    return (rotation @ np.diag([1., -1., -1.])).astype(np.float32)


def uavd4l_maps(map_root):
    directory = map_root / "allfeicuiwan"
    if map_root.name == "allfeicuiwan":
        directory = map_root
    # Prefer the pair on the same CRS as the supplied road mask.
    dom = directory / "DOM_wgs84.tif"
    dem = directory / "DEM" / "allfeicuiwan_wgs84.tif"
    if not (dom.is_file() and dem.is_file()):
        dom = directory / "DOM.tif"
        dem = directory / "DEM" / "allfeicuiwan.tif"
    mask = directory / "road_mask.tif"
    return dict(dom=dom, dem=dem, building_mask=None, road_mask=mask if mask.is_file() else None)


def uavd4l_sequence(root, name, start, stride, limit, map_root):
    pose_file = root / "poses" / f"{name}.txt"
    directory = root / "images" / name
    rows = []
    for number, line in enumerate(pose_file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 7 or Path(fields[0]).name != fields[0] or not fields[0].endswith("_0.png"):
            raise ValueError(f"Expected <id>_0.png lon lat alt roll pitch yaw at {pose_file}:{number}")
        frame_id = int(fields[0].removesuffix("_0.png"))
        values = list(map(float, fields[1:]))
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Non-finite pose at {pose_file}:{number}")
        fields_geo = dict(zip(("lon", "lat", "alt", "roll", "pitch", "yaw"), values))
        rows.append(dict(frame_id=frame_id, image=fields[0], **fields_geo))
    rows.sort(key=lambda row: row["frame_id"])
    rows = [row for row in rows if row["frame_id"] >= start][::stride]
    available = set(os.listdir(directory))
    rows = [r for r in rows if r["image"] in available][:limit or None]
    if not rows:
        raise ValueError(f"No RGB frames selected for {name}")
    paths = [directory / row["image"] for row in rows]
    camera = json.loads((root / "intrinsics.json").read_text(encoding="utf-8"))
    with Image.open(paths[0]) as image:
        if image.size != (camera["width"], camera["height"]):
            raise ValueError(f"{paths[0]} dimensions differ from intrinsics.json")
        hw = (image.height, image.width)
    intrinsic = np.array([[camera["fx"], 0, camera["cx"]],
                          [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=float)
    return SequenceData("UAVD4L", name, name, rows, paths, uavd4l_rotation(rows[0]),
                        intrinsic, hw, uavd4l_maps(map_root))
