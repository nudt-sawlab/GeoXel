#!/usr/bin/env python3
"""Prepare GeoXel maps for the area covered by a drone flight.

Each row of the pose file contains frame.jpg lon lat alt pitch roll heading.
Only the WGS84 longitude and latitude are used for map coverage and preview.
See the repository README for the complete example and existing-map workflow.

The default sources are Google satellite imagery, Copernicus GLO-30 and
OpenStreetMap. The output directory holds the EPSG:4326 GeoTIFFs, optional
OSM features and masks, a preview and reusable tile caches.
"""

import argparse
import io
import json
import math
import os
import sys
import time
import tempfile
from typing import Optional, Tuple

import numpy as np
import requests
from PIL import Image
import rasterio
import rasterio.crs
import rasterio.features
import rasterio.merge
import rasterio.transform
import rasterio.warp
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from shapely.geometry import mapping, shape

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ---------------------------------------------------------------------------
# Tile math (Web Mercator / EPSG:3857, standard XYZ slippy-map tiles)
# ---------------------------------------------------------------------------

def lon_to_tile_x(lon: float, zoom: int) -> int:
    return int(math.floor((lon + 180.0) / 360.0 * (2 ** zoom)))


def lat_to_tile_y(lat: float, zoom: int) -> int:
    lat_r = math.radians(lat)
    return int(math.floor((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi)
                          / 2.0 * (2 ** zoom)))


def tile_to_lonlat(tx: int, ty: int, zoom: int) -> Tuple[float, float]:
    """Return (lon, lat) of the NW corner of tile (tx, ty) at zoom."""
    n = 2 ** zoom
    lon = tx / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n)))
    lat = math.degrees(lat_r)
    return lon, lat


def tile_bounds_lonlat(tx: int, ty: int, zoom: int) -> Tuple[float, float, float, float]:
    """Return (west, south, east, north) lon/lat for tile (tx, ty)."""
    lon_w, lat_n = tile_to_lonlat(tx, ty, zoom)
    lon_e, lat_s = tile_to_lonlat(tx + 1, ty + 1, zoom)
    return lon_w, lat_s, lon_e, lat_n


def bbox_to_tile_range(west: float, south: float, east: float, north: float,
                       zoom: int) -> Tuple[int, int, int, int]:
    """Return inclusive tile index range (x_min, y_min, x_max, y_max)."""
    x_min = lon_to_tile_x(west, zoom)
    x_max = lon_to_tile_x(east, zoom)
    y_min = lat_to_tile_y(north, zoom)   # y increases southward
    y_max = lat_to_tile_y(south, zoom)
    return x_min, y_min, x_max, y_max


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------

def metres_to_deg_approx(metres: float, lat: float) -> Tuple[float, float]:
    """Rough conversion metres → (delta_lon, delta_lat) at given latitude."""
    lat_r = math.radians(lat)
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(lat_r)
    return metres / m_per_deg_lon, metres / m_per_deg_lat


def expand_bbox(west: float, south: float, east: float, north: float,
                margin_m: float) -> Tuple[float, float, float, float]:
    lat_c = (south + north) / 2.0
    dlon, dlat = metres_to_deg_approx(margin_m, lat_c)
    return west - dlon, south - dlat, east + dlon, north + dlat


# ---------------------------------------------------------------------------
# Pose-file parser
# ---------------------------------------------------------------------------

def parse_pose_file(pose_path: str) -> np.ndarray:
    """
    Parse pose file with lines:  frame.jpg lon lat alt pitch roll heading
    Returns (N, 6) float array [lon, lat, alt, pitch, roll, heading].
    Rows without six numeric fields after the filename are skipped.
    """
    rows = []
    with open(pose_path, "r") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            try:
                vals = [float(p) for p in parts[1:7]]
                rows.append(vals)
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No valid pose entries found in {pose_path}")
    return np.array(rows, dtype=np.float64)  # (N, 6)


# ---------------------------------------------------------------------------
# Step 1 – Download Google satellite tiles → dom.tif
# ---------------------------------------------------------------------------
# Google XYZ satellite tile URL (standard "s" layer)
_GOOGLE_TILE_URL = (
    "https://mt{s}.google.com/vt/lyrs=s"
    "&x={x}&y={y}&z={z}"
    "&hl=en&scale=1"
)
_GOOGLE_TILE_SIZE_PX = 256

# Fallback mirrors in case primary is throttled
_TILE_SERVERS = [0, 1, 2, 3]


def _download_tile(tx: int, ty: int, zoom: int,
                   session: requests.Session,
                   retries: int = 3,
                   tile_delay: float = 0.05) -> Optional[Image.Image]:
    """Download a single Google satellite tile, return PIL image or None."""
    last_exc = None
    for attempt in range(retries):
        s = _TILE_SERVERS[(tx + ty + attempt) % len(_TILE_SERVERS)]
        url = _GOOGLE_TILE_URL.format(s=s, x=tx, y=ty, z=zoom)
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            time.sleep(tile_delay)
            return img
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    print(f"  [WARN] Failed to download tile ({tx},{ty}): {last_exc}")
    return None


def download_dom(west: float, south: float, east: float, north: float,
                 output_path: str, zoom: int = 19,
                 tile_delay: float = 0.05) -> bool:
    """
    Download Google satellite tiles covering the bbox and merge them into a
    single EPSG:4326 GeoTIFF saved at output_path.

    Returns True on success.
    """
    x_min, y_min, x_max, y_max = bbox_to_tile_range(west, south, east, north, zoom)
    n_tiles_x = x_max - x_min + 1
    n_tiles_y = y_max - y_min + 1
    total = n_tiles_x * n_tiles_y

    print(f"[DOM] Downloading {total} tiles at zoom {zoom} "
          f"({n_tiles_x}×{n_tiles_y}) …")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Tile-cache directory alongside output
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(output_path)),
                             "_tile_cache")
    os.makedirs(cache_dir, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "GeoXel-research/1.0"
    })

    tile_paths = []
    iter_tiles = [(tx, ty)
                  for ty in range(y_min, y_max + 1)
                  for tx in range(x_min, x_max + 1)]

    if HAS_TQDM:
        iter_tiles = tqdm(iter_tiles, desc="Downloading tiles", unit="tile")

    for tx, ty in iter_tiles:
        cache_path = os.path.join(cache_dir, f"{zoom}_{tx}_{ty}.png")
        if not os.path.exists(cache_path):
            img = _download_tile(tx, ty, zoom, session, tile_delay=tile_delay)
            if img is None:
                print("[DOM] Missing imagery. Retry to resume from the tile cache.")
                return False
            img.save(cache_path)

        # Compute lon/lat bounds for this tile (EPSG:4326)
        t_west, t_south, t_east, t_north = tile_bounds_lonlat(tx, ty, zoom)
        transform = from_bounds(t_west, t_south, t_east, t_north,
                                _GOOGLE_TILE_SIZE_PX, _GOOGLE_TILE_SIZE_PX)
        tile_paths.append((cache_path, transform, t_west, t_south, t_east, t_north))

    # Merge all tiles into one GeoTIFF in EPSG:4326
    print(f"[DOM] Merging {len(tile_paths)} tiles …")
    src_files = []
    tmp_dir = tempfile.mkdtemp(prefix="dom_tiles_")
    try:
        for i, (png_path, transform, tw, ts, te, tn) in enumerate(tile_paths):
            tmp_tif = os.path.join(tmp_dir, f"t{i}.tif")
            img_np = np.array(Image.open(png_path).convert("RGB"))
            with rasterio.open(
                tmp_tif, "w",
                driver="GTiff",
                height=_GOOGLE_TILE_SIZE_PX, width=_GOOGLE_TILE_SIZE_PX,
                count=3, dtype="uint8",
                crs=rasterio.crs.CRS.from_epsg(4326),
                transform=transform,
            ) as dst:
                dst.write(img_np[:, :, 0], 1)
                dst.write(img_np[:, :, 1], 2)
                dst.write(img_np[:, :, 2], 3)
            src_files.append(rasterio.open(tmp_tif))

        mosaic, out_transform = rasterio.merge.merge(src_files)

        # The merged mosaic is the pixel-exact union of all downloaded tiles.
        # Each tile fully contains the bbox boundary that selected it
        # (lon_to_tile_x uses floor, so x_min/x_max are the tiles *containing*
        # west and east respectively, and the tile union therefore exceeds the
        # requested bbox on every side). No cropping needed; extra pixels only
        # help DOM matching.
        with rasterio.open(
            output_path, "w",
            driver="GTiff",
            height=mosaic.shape[1], width=mosaic.shape[2],
            count=3, dtype="uint8",
            crs=rasterio.crs.CRS.from_epsg(4326),
            transform=out_transform,
            compress="lzw",
        ) as dst:
            dst.write(mosaic)
    finally:
        for src in src_files:
            src.close()
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with rasterio.open(output_path) as src:
        b = src.bounds
        lat_c = (b.bottom + b.top) / 2.0
        _, deg_per_m = metres_to_deg_approx(1.0, lat_c)
        dlon_per_m = metres_to_deg_approx(1.0, lat_c)[0]
        res_m = (b.top - b.bottom) / src.height / deg_per_m
        print(f"[DOM] Written : {output_path}")
        print(f"      Size    : {src.width}x{src.height} px  (~{res_m:.2f} m/px at zoom {zoom})")
        print(f"      Bounds  : W={b.left:.5f} S={b.bottom:.5f} E={b.right:.5f} N={b.top:.5f}")
        print(f"      Exceeds requested bbox by: "
              f"W +{abs(b.left  - west) / dlon_per_m:.0f}m  "
              f"E +{abs(b.right - east) / dlon_per_m:.0f}m  "
              f"S +{abs(b.bottom - south) / deg_per_m:.0f}m  "
              f"N +{abs(b.top - north) / deg_per_m:.0f}m")
    return True


# ---------------------------------------------------------------------------
# Preview visualisation
# ---------------------------------------------------------------------------

def save_preview(dom_path: str,
                 bld_mask_path: Optional[str],
                 road_mask_path: Optional[str],
                 traj_lons: np.ndarray,
                 traj_lats: np.ndarray,
                 output_path: str,
                 max_px: int = 4096) -> None:
    """
    Save a JPEG preview of the DOM with building mask (red) and road mask
    (cyan) overlaid as semi-transparent colours, and the GPS trajectory
    plotted as a yellow polyline.

    The DOM is downscaled so the longer dimension is at most max_px pixels.
    """
    import rasterio
    import rasterio.transform

    print(f"[VIS] Generating preview (max {max_px}px) …")

    # --- Load and downscale DOM ---
    with rasterio.open(dom_path) as src:
        full_h, full_w = src.height, src.width
        scale = min(1.0, max_px / max(full_w, full_h))
        out_w = max(1, int(full_w * scale))
        out_h = max(1, int(full_h * scale))
        dom_rgb = src.read(
            out_shape=(3, out_h, out_w),
            resampling=Resampling.average,
        ).transpose(1, 2, 0).copy()   # (H, W, 3) uint8
        dom_bounds = src.bounds       # (left, bottom, right, top)

    canvas = dom_rgb.astype(np.float32)

    def _load_mask_scaled(mask_path):
        with rasterio.open(mask_path) as ms:
            m = ms.read(
                1,
                out_shape=(out_h, out_w),
                resampling=Resampling.nearest,
            )
        return m > 0   # bool (H, W)

    # --- Overlay road mask (cyan, α=0.45) ---
    if road_mask_path and os.path.exists(road_mask_path):
        road = _load_mask_scaled(road_mask_path)
        alpha = 0.45
        canvas[road, 0] = canvas[road, 0] * (1 - alpha) + 0   * alpha
        canvas[road, 1] = canvas[road, 1] * (1 - alpha) + 220 * alpha
        canvas[road, 2] = canvas[road, 2] * (1 - alpha) + 220 * alpha
        print(f"[VIS]   Road mask overlaid  ({road.sum()} px, "
              f"{road.sum()/road.size*100:.1f}%)")

    # --- Overlay building mask (red, α=0.45) ---
    if bld_mask_path and os.path.exists(bld_mask_path):
        bld = _load_mask_scaled(bld_mask_path)
        alpha = 0.45
        canvas[bld, 0] = canvas[bld, 0] * (1 - alpha) + 220 * alpha
        canvas[bld, 1] = canvas[bld, 1] * (1 - alpha) + 30  * alpha
        canvas[bld, 2] = canvas[bld, 2] * (1 - alpha) + 30  * alpha
        print(f"[VIS]   Building mask overlaid ({bld.sum()} px, "
              f"{bld.sum()/bld.size*100:.1f}%)")

    # --- Draw trajectory polyline ---
    if traj_lons is not None and len(traj_lons) > 0:
        lon_range = dom_bounds.right - dom_bounds.left
        lat_range = dom_bounds.top   - dom_bounds.bottom
        # longitude → pixel column (left=0)
        col = ((traj_lons - dom_bounds.left)   / lon_range * out_w).astype(int)
        # latitude  → pixel row (top=0, so invert)
        row = ((dom_bounds.top - traj_lats)    / lat_range * out_h).astype(int)
        col = np.clip(col, 0, out_w - 1)
        row = np.clip(row, 0, out_h - 1)

        # Draw thick yellow dots along trajectory
        dot_r = max(1, int(out_w / 800))
        for c, r in zip(col, row):
            r0, r1 = max(0, r - dot_r), min(out_h, r + dot_r + 1)
            c0, c1 = max(0, c - dot_r), min(out_w, c + dot_r + 1)
            canvas[r0:r1, c0:c1] = [255, 230, 0]

        # Draw start (green) and end (magenta) markers
        for (r, c), colour in [(( row[0],  col[0]),  [0, 220, 50]),
                                ((row[-1], col[-1]), [220, 0, 200])]:
            mr = max(2, dot_r * 3)
            r0, r1 = max(0, r - mr), min(out_h, r + mr + 1)
            c0, c1 = max(0, c - mr), min(out_w, c + mr + 1)
            canvas[r0:r1, c0:c1] = colour

    img = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    img.save(output_path, "JPEG", quality=88, optimize=True)
    mb = os.path.getsize(output_path) / 1e6
    print(f"[VIS] Preview saved: {output_path}  ({out_w}x{out_h} px, {mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Coverage verification
# ---------------------------------------------------------------------------

def verify_coverage(tif_path: str,
                    traj_west: float, traj_south: float,
                    traj_east: float, traj_north: float,
                    label: str = "") -> bool:
    """
    Check that *tif_path* bounds contain the trajectory bounding box.
    Prints a coverage report and returns True if coverage is complete.

    Guarantee chain:
      1. parse_pose_file → lons/lats min/max  (tight trajectory bbox)
      2. expand_bbox     → adds margin_m metres on every side
      3. bbox_to_tile_range uses floor(lon_to_tile_x) for x_min/x_max, which
         selects the tile *containing* each boundary point, so the merged
         mosaic west/east/south/north each exceed the expanded bbox.
      4. This function verifies step 3 by comparing actual raster bounds.
    """
    if not os.path.exists(tif_path):
        print(f"[VERIFY] {label} MISSING – cannot check coverage.")
        return False

    with rasterio.open(tif_path) as src:
        b = src.bounds

    lat_c = (traj_south + traj_north) / 2.0
    dlon_per_m, dlat_per_m = metres_to_deg_approx(1.0, lat_c)

    margins = {
        "W": (traj_west  - b.left)   / dlon_per_m,   # positive = tif extends beyond traj
        "E": (b.right    - traj_east) / dlon_per_m,
        "S": (traj_south - b.bottom)  / dlat_per_m,
        "N": (b.top      - traj_north)/ dlat_per_m,
    }

    ok = all(v >= 0 for v in margins.values())
    status = "OK" if ok else "COVERAGE GAP"
    tag = f"[VERIFY:{label}]" if label else "[VERIFY]"
    print(f"{tag} {status} — raster bounds vs trajectory bbox (positive = extra coverage):")
    for side, m in margins.items():
        flag = "" if m >= 0 else "  *** GAP ***"
        print(f"  {side}: {m:+.1f} m{flag}")
    if not ok:
        print(f"{tag} WARNING: raster does NOT fully cover trajectory – re-run without --skip_dom/dem.")
    return ok


# ---------------------------------------------------------------------------
# Step 2 – Download DEM → dem.tif
# ---------------------------------------------------------------------------

def download_dem_copernicus(west: float, south: float, east: float, north: float,
                             output_path: str) -> bool:
    """
    Download Copernicus GLO-30 DEM tiles from the AWS public bucket
    (no authentication required) and mosaic them.

    Tile naming: Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif
    Bucket URL:  https://copernicus-dem-30m.s3.amazonaws.com/
    """
    # Integer tile range (1°×1° tiles)
    lat_tiles = range(int(math.floor(south)), int(math.ceil(north)))
    lon_tiles = range(int(math.floor(west)),  int(math.ceil(east)))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(output_path)),
                             "_dem_cache")
    os.makedirs(cache_dir, exist_ok=True)

    base_url = "https://copernicus-dem-30m.s3.amazonaws.com"
    tile_paths = []
    session = requests.Session()

    for lat in lat_tiles:
        for lon in lon_tiles:
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            tile_name = (f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00"
                         f"_{ew}{abs(lon):03d}_00_DEM")
            url = f"{base_url}/{tile_name}/{tile_name}.tif"
            local_path = os.path.join(cache_dir, f"{tile_name}.tif")
            if not os.path.exists(local_path):
                print(f"  [DEM] Downloading {tile_name} …")
                try:
                    resp = session.get(url, timeout=60)
                    if resp.status_code == 404:
                        print(f"  [DEM] Tile not found (ocean/no-data): {tile_name}")
                        continue
                    resp.raise_for_status()
                    with open(local_path, "wb") as fh:
                        fh.write(resp.content)
                except Exception as exc:
                    print(f"  [DEM] WARN: Failed to download {tile_name}: {exc}")
                    continue
            tile_paths.append(local_path)

    if not tile_paths:
        print("[DEM] ERROR: No DEM tiles downloaded.")
        return False

    print(f"[DEM] Merging {len(tile_paths)} Copernicus tiles …")
    src_files = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, out_transform = rasterio.merge.merge(src_files)
        crs = src_files[0].crs

        # Crop to bbox
        tmp_tif = output_path + ".tmp.tif"
        with rasterio.open(
            tmp_tif, "w",
            driver="GTiff",
            height=mosaic.shape[1], width=mosaic.shape[2],
            count=1, dtype=mosaic.dtype,
            crs=crs,
            transform=out_transform,
            compress="lzw",
        ) as dst:
            dst.write(mosaic)

        # Reproject/crop to EPSG:4326 exactly matching bbox
        with rasterio.open(tmp_tif) as src:
            dst_transform, dst_w, dst_h = rasterio.warp.calculate_default_transform(
                src.crs, rasterio.crs.CRS.from_epsg(4326),
                src.width, src.height,
                left=west, bottom=south, right=east, top=north,
            )
            dst_data = np.zeros((1, dst_h, dst_w), dtype=np.float32)
            rasterio.warp.reproject(
                source=rasterio.band(src, 1),
                destination=dst_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=rasterio.crs.CRS.from_epsg(4326),
                resampling=Resampling.bilinear,
            )
        os.remove(tmp_tif)

        with rasterio.open(
            output_path, "w",
            driver="GTiff",
            height=dst_h, width=dst_w,
            count=1, dtype="float32",
            crs=rasterio.crs.CRS.from_epsg(4326),
            transform=dst_transform,
            compress="lzw",
        ) as dst:
            dst.write(dst_data)
    finally:
        for src in src_files:
            src.close()

    with rasterio.open(output_path) as src:
        data = src.read(1)
        valid = data[data > -9000]
        print(f"[DEM] Written: {output_path}")
        print(f"      Size: {src.width}×{src.height}, "
              f"elev=[{valid.min():.1f}, {valid.max():.1f}] m")
    return True


def download_dem_opentopo(west: float, south: float, east: float, north: float,
                          output_path: str, api_key: str,
                          dem_type: str = "SRTMGL1") -> bool:
    """Download DEM via OpenTopography REST API (free API key required)."""
    url = (
        "https://portal.opentopography.org/API/globaldem"
        f"?demtype={dem_type}"
        f"&south={south}&north={north}&west={west}&east={east}"
        f"&outputFormat=GTiff&API_Key={api_key}"
    )
    print(f"[DEM] Requesting OpenTopography {dem_type} …")
    resp = requests.get(url, timeout=300, stream=True)
    if resp.status_code != 200:
        print(f"[DEM] ERROR: OpenTopography returned {resp.status_code}: {resp.text[:200]}")
        return False
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=65536):
            fh.write(chunk)
    with rasterio.open(output_path) as src:
        data = src.read(1)
        print(f"[DEM] Written: {output_path}")
        print(f"      Size: {src.width}×{src.height}, "
              f"elev=[{data.min():.1f}, {data.max():.1f}] m")
    return True


def download_dem_srtm_package(west: float, south: float, east: float, north: float,
                               output_path: str) -> bool:
    """
    Download SRTM1 tiles directly from AWS S3 (no system GDAL tools required).
    Tiles are gzipped HGT files (3601×3601 int16 big-endian, 1°×1° each).
    """
    import gzip

    lat_tiles = range(int(math.floor(south)), int(math.ceil(north)))
    lon_tiles = range(int(math.floor(west)),  int(math.ceil(east)))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(output_path)),
                             "_srtm_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # SRTM1: 3601×3601 int16, 1 arc-second resolution
    TILE_SIZE = 3601
    session = requests.Session()

    tile_arrays = []   # list of (lat_floor, lon_floor, ndarray 3601×3601)

    for lat in lat_tiles:
        for lon in lon_tiles:
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            tile_name = f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"
            ns_dir    = f"{ns}{abs(lat):02d}"
            gz_url    = (f"https://s3.amazonaws.com/elevation-tiles-prod"
                         f"/skadi/{ns_dir}/{tile_name}.hgt.gz")
            local_gz  = os.path.join(cache_dir, f"{tile_name}.hgt.gz")
            local_hgt = os.path.join(cache_dir, f"{tile_name}.hgt")

            # Download gz if not cached
            if not os.path.exists(local_gz) and not os.path.exists(local_hgt):
                print(f"  [DEM] Downloading SRTM1 {tile_name} …")
                try:
                    resp = session.get(gz_url, timeout=120)
                    if resp.status_code == 404:
                        print(f"  [DEM] Tile not found: {tile_name}")
                        continue
                    resp.raise_for_status()
                    with open(local_gz, "wb") as fh:
                        fh.write(resp.content)
                except Exception as exc:
                    print(f"  [DEM] WARN: {tile_name}: {exc}")
                    continue

            # Decompress
            if not os.path.exists(local_hgt):
                try:
                    with gzip.open(local_gz, "rb") as gz_fh:
                        raw = gz_fh.read()
                    with open(local_hgt, "wb") as fh:
                        fh.write(raw)
                except Exception as exc:
                    print(f"  [DEM] WARN: decompress {tile_name}: {exc}")
                    continue

            # Parse HGT (big-endian int16, rows from N to S)
            try:
                data = np.frombuffer(open(local_hgt, "rb").read(),
                                     dtype=">i2").reshape(TILE_SIZE, TILE_SIZE)
                data = data.astype(np.float32)
                data[data == -32768] = np.nan
                tile_arrays.append((lat, lon, data))
            except Exception as exc:
                print(f"  [DEM] WARN: parse {tile_name}: {exc}")
                continue

    if not tile_arrays:
        print("[DEM] ERROR: No SRTM tiles downloaded.")
        return False

    # Mosaic tiles (each tile covers [lat, lat+1] × [lon, lon+1])
    lat_min = min(t[0] for t in tile_arrays)
    lat_max = max(t[0] for t in tile_arrays) + 1
    lon_min = min(t[1] for t in tile_arrays)
    lon_max = max(t[1] for t in tile_arrays) + 1

    n_lat_tiles = lat_max - lat_min
    n_lon_tiles = lon_max - lon_min
    # Mosaic size (overlapping edges → use TILE_SIZE-1 per tile + 1 for last)
    mosaic_h = n_lat_tiles * (TILE_SIZE - 1) + 1
    mosaic_w = n_lon_tiles * (TILE_SIZE - 1) + 1
    mosaic = np.full((mosaic_h, mosaic_w), np.nan, dtype=np.float32)

    for (lat, lon, arr) in tile_arrays:
        row0 = (lat_max - lat - 1) * (TILE_SIZE - 1)   # N-to-S ordering
        col0 = (lon - lon_min)     * (TILE_SIZE - 1)
        mosaic[row0:row0 + TILE_SIZE, col0:col0 + TILE_SIZE] = arr

    # Build transform for the mosaic (top-left = lat_max, lon_min)
    res = 1.0 / (TILE_SIZE - 1)   # 1 arc-second ≈ 1/3600 °
    mosaic_transform = rasterio.transform.from_bounds(
        lon_min, lat_min, lon_max, lat_max, mosaic_w, mosaic_h
    )
    mosaic_crs = rasterio.crs.CRS.from_epsg(4326)

    # Write temporary mosaic then crop/resample to bbox
    tmp_tif = output_path + ".srtm_tmp.tif"
    try:
        with rasterio.open(
            tmp_tif, "w",
            driver="GTiff",
            height=mosaic_h, width=mosaic_w,
            count=1, dtype="float32",
            crs=mosaic_crs,
            transform=mosaic_transform,
            compress="lzw",
            nodata=np.nan,
        ) as dst:
            dst.write(mosaic[np.newaxis])

        with rasterio.open(tmp_tif) as src:
            # Compute output size for the bbox at native SRTM1 resolution (~1 arcsec)
            res_deg = 1.0 / (TILE_SIZE - 1)
            dst_w = max(1, int(round((east  - west)  / res_deg)))
            dst_h = max(1, int(round((north - south) / res_deg)))
            dst_transform = rasterio.transform.from_bounds(
                west, south, east, north, dst_w, dst_h
            )
            dst_data = np.zeros((1, dst_h, dst_w), dtype=np.float32)
            rasterio.warp.reproject(
                source=rasterio.band(src, 1),
                destination=dst_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=rasterio.crs.CRS.from_epsg(4326),
                resampling=Resampling.bilinear,
            )
    finally:
        if os.path.exists(tmp_tif):
            os.remove(tmp_tif)

    with rasterio.open(
        output_path, "w",
        driver="GTiff",
        height=dst_h, width=dst_w,
        count=1, dtype="float32",
        crs=rasterio.crs.CRS.from_epsg(4326),
        transform=dst_transform,
        compress="lzw",
    ) as dst:
        dst.write(dst_data)

    with rasterio.open(output_path) as src:
        data = src.read(1)
        valid = data[np.isfinite(data)]
        print(f"[DEM] Written: {output_path}")
        print(f"      Size: {src.width}×{src.height}, "
              f"elev=[{valid.min():.1f}, {valid.max():.1f}] m  (SRTM1)")
    return True


def download_dem(west: float, south: float, east: float, north: float,
                 output_path: str,
                 source: str = "copernicus",
                 api_key: Optional[str] = None) -> bool:
    """Dispatch DEM download to the selected source."""
    if source == "copernicus":
        return download_dem_copernicus(west, south, east, north, output_path)
    elif source == "opentopo":
        if not api_key:
            print("[DEM] ERROR: --dem_api_key required for opentopo source.")
            return False
        return download_dem_opentopo(west, south, east, north, output_path, api_key)
    elif source == "srtm":
        return download_dem_srtm_package(west, south, east, north, output_path)
    else:
        print(f"[DEM] Unknown source: {source}")
        return False


# ---------------------------------------------------------------------------
# Step 3 – Download OSM (buildings + roads) via Overpass API
# ---------------------------------------------------------------------------

_OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def _overpass_query(query: str, timeout_s: int = 180) -> Optional[dict]:
    """Send an Overpass QL query, return parsed JSON or None."""
    for endpoint in _OVERPASS_ENDPOINTS:
        try:
            resp = requests.post(
                endpoint,
                data={"data": query},
                timeout=timeout_s + 30,
                headers={"User-Agent": "GeoXel-research/1.0"},
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            print(f"  [OSM] Endpoint {endpoint} failed: {exc}")
            time.sleep(3)
    return None


def _osm_to_polygon_features(elements: list, kind: str) -> list:
    """
    Convert Overpass 'way' elements (with geometry) to GeoJSON features.
    Returns list of GeoJSON Feature dicts.
    """
    features = []
    for el in elements:
        if el.get("type") != "way":
            continue
        geom_pts = el.get("geometry", [])
        if len(geom_pts) < 2:
            continue
        coords = [[p["lon"], p["lat"]] for p in geom_pts]
        if kind == "building" and len(coords) >= 4:
            # Close the ring if needed
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            geom = {"type": "Polygon", "coordinates": [coords]}
        else:  # road
            geom = {"type": "LineString", "coordinates": coords}
        tags = el.get("tags", {})
        features.append({
            "type": "Feature",
            "geometry": geom,
            "properties": {k: v for k, v in tags.items()},
        })
    return features


def download_osm(west: float, south: float, east: float, north: float,
                 buildings_path: str, roads_path: str) -> Tuple[bool, bool]:
    """
    Download OSM buildings and roads for the bbox via Overpass API.
    Saves buildings.geojson and roads.geojson.
    Returns (buildings_ok, roads_ok).
    """
    bbox_str = f"{south},{west},{north},{east}"
    os.makedirs(os.path.dirname(os.path.abspath(buildings_path)), exist_ok=True)

    # --- Buildings ---
    bld_query = f"""
[out:json][timeout:180][bbox:{bbox_str}];
(
  way["building"];
  way["building:part"];
);
out geom;
"""
    print(f"[OSM] Querying buildings in bbox ({west:.4f},{south:.4f},{east:.4f},{north:.4f}) …")
    bld_data = _overpass_query(bld_query)
    bld_ok = False
    if bld_data and "elements" in bld_data:
        bld_features = _osm_to_polygon_features(bld_data["elements"], "building")
        fc = {"type": "FeatureCollection", "features": bld_features}
        with open(buildings_path, "w") as fh:
            json.dump(fc, fh)
        print(f"[OSM] Buildings: {len(bld_features)} polygons → {buildings_path}")
        bld_ok = True
    else:
        print("[OSM] WARN: Buildings query failed or empty.")

    # --- Roads ---
    road_query = f"""
[out:json][timeout:180][bbox:{bbox_str}];
(
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|track|path|footway|cycleway|living_street|road)$"];
);
out geom;
"""
    print(f"[OSM] Querying roads …")
    road_data = _overpass_query(road_query)
    road_ok = False
    if road_data and "elements" in road_data:
        road_features = _osm_to_polygon_features(road_data["elements"], "road")
        fc = {"type": "FeatureCollection", "features": road_features}
        with open(roads_path, "w") as fh:
            json.dump(fc, fh)
        print(f"[OSM] Roads: {len(road_features)} linestrings → {roads_path}")
        road_ok = True
    else:
        print("[OSM] WARN: Roads query failed or empty.")

    return bld_ok, road_ok


# ---------------------------------------------------------------------------
# Step 4 – Rasterise buildings and roads onto DOM grid
# ---------------------------------------------------------------------------

def _get_dom_profile(dom_path: str) -> dict:
    """Return rasterio profile dict for the DOM (used as rasterisation grid)."""
    with rasterio.open(dom_path) as src:
        return {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
        }


def rasterise_buildings(buildings_path: str, dom_path: str, output_path: str) -> bool:
    """
    Rasterise building polygons onto the DOM grid.
    Output: single-band uint8 GeoTIFF (0=non-building, 255=building).
    """
    if not os.path.exists(buildings_path):
        print("[MASK] buildings.geojson not found, skipping building_mask.")
        return False

    profile = _get_dom_profile(dom_path)
    with open(buildings_path) as fh:
        fc = json.load(fh)

    shapes = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry")
        if geom and geom.get("type") in ("Polygon", "MultiPolygon"):
            try:
                shapes.append((geom, 255))
            except Exception:
                pass

    mask = np.zeros((profile["height"], profile["width"]), dtype=np.uint8)
    if shapes:
        mask = rasterio.features.rasterize(
            shapes,
            out_shape=(profile["height"], profile["width"]),
            transform=profile["transform"],
            fill=0,
            dtype=np.uint8,
            all_touched=False,
        )

    with rasterio.open(
        output_path, "w",
        driver="GTiff",
        height=profile["height"], width=profile["width"],
        count=1, dtype="uint8",
        crs=profile["crs"],
        transform=profile["transform"],
        compress="lzw",
    ) as dst:
        dst.write(mask, 1)

    pct = (mask > 0).sum() / mask.size * 100
    print(f"[MASK] Building mask: {pct:.1f}% buildings → {output_path}")
    return True


def rasterise_roads(roads_path: str, dom_path: str, output_path: str,
                    road_buffer_m: float = 5.0) -> bool:
    """
    Rasterise road LineStrings (with a buffer) onto the DOM grid.
    Buffer converts centrelines to approximate road-surface zones (safe zone).
    Output: single-band uint8 GeoTIFF (0=non-road, 255=road safe zone).

    road_buffer_m: half-width of the road buffer in metres.
    The buffer is applied in approximate degrees using the centre latitude.
    """
    if not os.path.exists(roads_path):
        print("[MASK] roads.geojson not found, skipping road_mask.")
        return False

    profile = _get_dom_profile(dom_path)

    # Estimate degrees per metre at centre latitude
    with rasterio.open(dom_path) as src:
        bounds = src.bounds
    lat_c = (bounds.bottom + bounds.top) / 2.0
    _, deg_per_m_lat = metres_to_deg_approx(1.0, lat_c)
    deg_per_m_lon = metres_to_deg_approx(1.0, lat_c)[0]
    # Use average for buffer (roads go in all directions)
    deg_buffer = road_buffer_m * (deg_per_m_lat + deg_per_m_lon) / 2.0

    with open(roads_path) as fh:
        fc = json.load(fh)

    buffered_shapes = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        try:
            geom_shape = shape(geom)
            if geom_shape.is_empty:
                continue
            buffered = geom_shape.buffer(deg_buffer, cap_style=2, join_style=2)
            if not buffered.is_empty:
                buffered_shapes.append((mapping(buffered), 255))
        except Exception:
            pass

    mask = np.zeros((profile["height"], profile["width"]), dtype=np.uint8)
    if buffered_shapes:
        mask = rasterio.features.rasterize(
            buffered_shapes,
            out_shape=(profile["height"], profile["width"]),
            transform=profile["transform"],
            fill=0,
            dtype=np.uint8,
            all_touched=True,
        )

    with rasterio.open(
        output_path, "w",
        driver="GTiff",
        height=profile["height"], width=profile["width"],
        count=1, dtype="uint8",
        crs=profile["crs"],
        transform=profile["transform"],
        compress="lzw",
    ) as dst:
        dst.write(mask, 1)

    pct = (mask > 0).sum() / mask.size * 100
    print(f"[MASK] Road mask ({road_buffer_m}m buffer): {pct:.1f}% road zone → {output_path}")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess drone scene: download DOM, DEM, OSM for a GPS pose file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--pose_file", required=True,
        help="GPS pose text file: 'frame.jpg lon lat alt pitch roll heading' per line.",
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Output directory (e.g. /path/to/SceneName_DOM).",
    )
    parser.add_argument(
        "--margin_m", type=float, default=300.0,
        help="Margin around trajectory bounding box in metres.",
    )
    parser.add_argument(
        "--zoom", type=int, default=19,
        help="Google Maps tile zoom level (18=~0.6m/px, 19=~0.3m/px, 20=~0.15m/px).",
    )
    parser.add_argument(
        "--tile_delay", type=float, default=0.05,
        help="Delay in seconds between tile downloads (be polite to the server).",
    )
    parser.add_argument(
        "--road_buffer_m", type=float, default=5.0,
        help="Half-width of road buffer for safe-zone mask, in metres.",
    )
    parser.add_argument(
        "--dem_source", choices=["copernicus", "opentopo", "srtm"],
        default="copernicus",
        help="DEM data source.",
    )
    parser.add_argument(
        "--dem_api_key", default=None,
        help="OpenTopography API key (only required for --dem_source opentopo).",
    )
    parser.add_argument(
        "--skip_dom", action="store_true",
        help="Skip DOM download (use existing dom.tif).",
    )
    parser.add_argument(
        "--skip_dem", action="store_true",
        help="Skip DEM download (use existing dem.tif).",
    )
    parser.add_argument(
        "--skip_osm", action="store_true",
        help="Skip OSM download (use existing buildings/roads .geojson).",
    )
    parser.add_argument(
        "--skip_masks", action="store_true",
        help="Skip mask rasterisation.",
    )
    parser.add_argument(
        "--skip_vis", action="store_true",
        help="Skip preview image generation.",
    )
    parser.add_argument(
        "--vis_max_px", type=int, default=4096,
        help="Max pixel dimension (width or height) for the preview image.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # ---- Parse pose file → bbox ----
    print(f"[POSE] Parsing {args.pose_file} …")
    pose_data = parse_pose_file(args.pose_file)   # (N, 6): lon lat alt pitch roll heading
    lons = pose_data[:, 0]
    lats = pose_data[:, 1]
    print(f"  {len(lons)} frames, lon=[{lons.min():.5f}, {lons.max():.5f}], "
          f"lat=[{lats.min():.5f}, {lats.max():.5f}]")

    west0, south0, east0, north0 = lons.min(), lats.min(), lons.max(), lats.max()
    west, south, east, north = expand_bbox(west0, south0, east0, north0, args.margin_m)
    print(f"  Bbox + {args.margin_m:.0f}m margin: "
          f"W={west:.5f} S={south:.5f} E={east:.5f} N={north:.5f}")

    dom_path      = os.path.join(out_dir, "dom.tif")
    dem_path      = os.path.join(out_dir, "dem.tif")
    bld_path      = os.path.join(out_dir, "buildings.geojson")
    road_path     = os.path.join(out_dir, "roads.geojson")
    bld_mask_path = os.path.join(out_dir, "building_mask.tif")
    road_mask_path = os.path.join(out_dir, "road_mask.tif")

    # ---- Step 1: DOM ----
    if not args.skip_dom:
        if os.path.exists(dom_path):
            print(f"[DOM] Already exists, skipping: {dom_path}")
        else:
            ok = download_dom(west, south, east, north, dom_path,
                              zoom=args.zoom, tile_delay=args.tile_delay)
            if not ok:
                print("[DOM] FAILED – aborting.")
                sys.exit(1)
    else:
        print(f"[DOM] Skipped (--skip_dom). Using existing: {dom_path}")

    if not os.path.exists(dom_path):
        print(f"[ERROR] dom.tif not found at {dom_path}. Cannot continue.")
        sys.exit(1)

    # ---- Step 2: DEM ----
    if not args.skip_dem:
        if os.path.exists(dem_path):
            print(f"[DEM] Already exists, skipping: {dem_path}")
        else:
            ok = download_dem(west, south, east, north, dem_path,
                              source=args.dem_source, api_key=args.dem_api_key)
            if not ok:
                sys.exit("[DEM] Download failed. Retry or supply dem.tif before inference.")
    else:
        print(f"[DEM] Skipped (--skip_dem). Using existing: {dem_path}")

    # ---- Step 3: OSM ----
    if not args.skip_osm:
        bld_ok = os.path.exists(bld_path)
        road_ok = os.path.exists(road_path)
        if bld_ok and road_ok:
            print(f"[OSM] Both GeoJSONs already exist, skipping.")
        else:
            new_bld_ok, new_road_ok = download_osm(
                west, south, east, north, bld_path, road_path
            )
            bld_ok = bld_ok or new_bld_ok
            road_ok = road_ok or new_road_ok
    else:
        print(f"[OSM] Skipped (--skip_osm).")
        bld_ok = os.path.exists(bld_path)
        road_ok = os.path.exists(road_path)

    # ---- Step 4: Rasterise masks ----
    if not args.skip_masks:
        if bld_ok:
            rasterise_buildings(bld_path, dom_path, bld_mask_path)
        else:
            print("[MASK] No buildings GeoJSON, skipping building_mask.")

        if road_ok:
            rasterise_roads(road_path, dom_path, road_mask_path,
                            road_buffer_m=args.road_buffer_m)
        else:
            print("[MASK] No roads GeoJSON, skipping road_mask.")
    else:
        print("[MASK] Skipped (--skip_masks).")

    # ---- Step 5: Coverage verification ----
    print("\n[VERIFY] Checking that raster bounds cover the trajectory …")
    dom_ok = verify_coverage(dom_path, west0, south0, east0, north0, label="DOM")
    verify_coverage(dem_path, west0, south0, east0, north0, label="DEM")
    if not dom_ok:
        print("[VERIFY] WARNING: DOM coverage is incomplete – DOM matching may fail near trajectory edges.")
    # ---- Step 6: Preview visualisation ----
    vis_path = os.path.join(out_dir, "preview.jpg")
    if not args.skip_vis:
        save_preview(
            dom_path,
            bld_mask_path if os.path.exists(bld_mask_path) else None,
            road_mask_path if os.path.exists(road_mask_path) else None,
            lons, lats,
            vis_path,
            max_px=args.vis_max_px,
        )
    else:
        print("[VIS] Skipped (--skip_vis).")
    # ---- Summary ----
    print("\n[DONE] Output files:")
    for p in [dom_path, dem_path, bld_path, road_path, bld_mask_path, road_mask_path]:
        exists = "OK" if os.path.exists(p) else "MISSING"
        size = ""
        if os.path.exists(p):
            mb = os.path.getsize(p) / 1e6
            size = f" ({mb:.1f} MB)"
        print(f"  [{exists}] {p}{size}")


if __name__ == "__main__":
    main()
