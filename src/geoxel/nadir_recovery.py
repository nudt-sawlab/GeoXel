"""Recover camera positions during extended map outages in nadir SynCity-6 flights.

Between keyframes a similarity captures image translation, yaw and apparent
ground scale. Local DOM correlation bounds drift. The known first camera and
DEM supply a metric origin. This fallback has no access to reference tracks
and makes no claim about the depth head or the 3D pointmap.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

_WIDTH = 480
_STEP = 5
_MIN_CORRELATION = .26


def _read(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Cannot decode recovery keyframe {path}")
    h, w = image.shape
    return cv2.resize(image, (_WIDTH, round(h * _WIDTH / w)), interpolation=cv2.INTER_AREA)


def _motion(previous, current, prior):
    """Robust current-to-previous similarity around the image center."""
    h, w = current.shape
    center = np.array([w, h]) / 2
    points = cv2.goodFeaturesToTrack(current, 300, .001, 9, blockSize=5)
    if points is None:
        return None

    def fit(seed):
        predicted = (points - center) @ seed[:, :2].T + seed[:, 2] + center
        matches, status, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, points, predicted.astype(np.float32), winSize=(19, 19),
            maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        keep = ((status.ravel() > 0) & (matches[:, 0] >= 0).all(1)
                & (matches[:, 0] < [w, h]).all(1))
        if keep.sum() < 13:
            return None
        transform, inliers = cv2.estimateAffinePartial2D(
            points[keep, 0] - center, matches[keep, 0] - center, ransacReprojThreshold=1.6)
        if (transform is None or inliers.sum() < 13 or
                not .94 < np.linalg.norm(transform[:, 0]) < 1.06 or
                abs(transform[1, 0]) > .20 or np.linalg.norm(transform[:, 2]) > 140):
            return None
        return transform, int(inliers.sum())

    best = fit(prior) if prior is not None else None
    if best is None or np.linalg.norm(best[0][:, 2] - prior[:, 2]) > 15:
        seed = np.eye(2, 3)
        shift, response = cv2.phaseCorrelate(current.astype('f'), previous.astype('f'))
        if response > .03:
            seed[:, 2] = shift
        other = fit(seed)
        if other is not None and (best is None or other[1] > best[1]):
            best = other
    if best is None:
        return None
    if prior is not None and best[1] < 50 and np.linalg.norm(best[0][:, 2] - prior[:, 2]) > 38:
        return None
    return best[0]


def _contrast(image):
    # Remove slow illumination changes between the flight and the orthophoto.
    image = cv2.GaussianBlur(image.astype('f'), (5, 5), 1.)
    band = image - cv2.GaussianBlur(image, (21, 21), 4.)
    return band / np.sqrt(cv2.GaussianBlur(band * band, (21, 21), 4.) + 15.)


def _template(image, width=112):
    size = (width, round(width * image.shape[0] / _WIDTH))
    return _contrast(cv2.resize(image, size, interpolation=cv2.INTER_AREA))


def _search(dom, query, pixel, axes, radius, candidates):
    """Match a zero-mean image patch to the DOM in camera-aligned coordinates."""
    if query.std() < .05:
        return 0., np.zeros(2), np.eye(2)
    h, w = query.shape
    size = (w + 2 * radius, h + 2 * radius)
    best = (-1., np.zeros(2), np.eye(2))
    for yaw, scale in candidates:
        c, s = np.cos(yaw), np.sin(yaw)
        correction = scale * np.array([[c, -s], [s, c]])
        basis = axes @ correction * (_WIDTH / w)
        affine = np.column_stack((basis, pixel - basis @ (np.array(size) / 2)))
        patch = cv2.warpAffine(dom, affine, size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        scores = cv2.matchTemplate(_contrast(patch), query, cv2.TM_CCOEFF_NORMED)
        _, score, _, peak = cv2.minMaxLoc(scores)
        if score > best[0]:
            shift = correction @ (np.array(peak) - radius) * (_WIDTH / w)
            best = score, shift, correction
    return best


def _initial_scale(dom, templates, motions, basis, origin, projection):
    # Multiple footprints resolve the scale ambiguity of a single road or field.
    centers, bases = [np.zeros(2)], [basis]
    for motion in motions[:32]:
        centers.append(centers[-1] + bases[-1] @ motion[:, 2])
        bases.append(bases[-1] @ motion[:, :2])

    def score(scale):
        return np.mean([
            _search(dom, templates[i], origin + projection @ centers[i] * scale,
                    projection @ bases[i] * scale, 12, [(0, 1)])[0]
            for i in range(0, len(centers), 4)])

    return max((float(score(s)), float(s)) for s in np.arange(.4, 1.61, .02))


def _track(images, frame_ids, dom, origin, projection, basis):
    """Track meters per image pixel and position. Reset motion across dropped frames."""
    gaps = np.diff(frame_ids) > 2 * np.median(np.diff(frame_ids))
    templates = [_template(image) for image in images]
    motions, prior, tracked = [], None, []
    missed = 0
    for i, gap in enumerate(gaps):
        if gap:
            prior = None
        estimate = None if gap else _motion(images[i], images[i + 1], prior)
        tracked.append(estimate is not None)
        missed = 0 if estimate is not None else missed + 1
        if estimate is not None or missed > 6:
            prior = estimate
        motions.append(prior if prior is not None else np.eye(2, 3))
    first_run = np.flatnonzero(gaps)[0] if gaps.any() else len(motions)
    seed, scale = _initial_scale(dom, templates, motions[:first_run], basis, origin, projection)
    info = dict(initial_correlation=seed, initial_scale=scale, keyframes=len(images),
                flow_failures=tracked.count(False), frame_gaps=int(gaps.sum()))
    if seed < .20 or info["flow_failures"] > len(images) * .25:
        return None, info
    basis = basis * scale
    center = np.zeros(2)
    positions, scales, scores = [center], [np.linalg.norm(basis[:, 0])], [seed]
    local = [(0., 1.), (.035, 1.), (-.035, 1.), (0., 1.035), (0., .965)]
    wide = [(a, s) for a in (0., -.09, .09, -.18, .18) for s in (.9, 1., 1.1)]
    lost = 0
    for i, motion in enumerate(motions):
        center = center + basis @ motion[:, 2]
        basis = basis @ motion[:, :2]
        pixel, axes = origin + projection @ center, projection @ basis
        if gaps[i]:
            # Ordinary flow is invalid across a long acquisition break. Require
            # a new global measurement before accepting the disconnected run.
            grid = ((a, s) for a in np.arange(-1., 1.01, .07) for s in np.arange(.65, 1.55, .06))
            score, shift, update = _search(dom, _template(images[i + 1], 88), pixel, axes, 130, grid)
            if score < .4:
                return None, info
            center = center + basis @ shift
            basis = basis @ update
            pixel, axes = origin + projection @ center, projection @ basis
        query = templates[i + 1]
        score, shift, update = _search(dom, query, pixel, axes, 18, local)
        if lost >= 2 and score < .29:
            candidate = _search(dom, query, pixel, axes, 55, wide)
            if candidate[0] > max(.29, score):
                score, shift, update = candidate
        if score > _MIN_CORRELATION:
            center = center + .8 * (basis @ shift)
            basis = basis @ (.6 * np.eye(2) + .4 * update)
            lost = 0
        else:
            lost += 1
        positions.append(center)
        scales.append(np.linalg.norm(basis[:, 0]))
        if not .15 < scales[-1] / scales[0] < 5.:
            return None, info
        scores.append(score)
    scores = np.asarray(scores)
    matched = scores > _MIN_CORRELATION
    info.update(median_correlation=float(np.median(scores)), matched_keyframes=int(matched.sum()))
    if info["matched_keyframes"] < len(scores) * .4:
        return None, info
    # Measured motion can bridge a longer map outage. Limit dead reckoning
    # when both image tracking and registration fail.
    measured = matched | np.r_[True, tracked]
    support = (distance_transform_edt(~matched) <= 60) & (distance_transform_edt(~measured) <= 3)
    info["flow_only_keyframes"] = int((support & ~matched).sum())
    return (np.asarray(positions), np.asarray(scales), motions, gaps, support), info


def _relative_height(map_z, scales, motions, gaps, focal, correlation):
    """Match short-term optical expansion to the slowly varying DEM height datum."""
    # Scale between views of the same ground patch gives relative range. Pixel
    # correlation can change the fitted footprint abruptly over changing relief.
    # Estimate the range bias robustly, restarting at each acquisition break.
    ratios = np.linalg.norm(np.asarray(motions)[:, :, 0], axis=1)
    result = map_z.copy()
    datum = 0.
    for idx in np.split(np.arange(len(map_z)), np.flatnonzero(gaps) + 1):
        start = idx[0]
        relative = scales[start] * focal * np.r_[1., ratios[start:idx[-1]]].cumprod()
        if not np.isfinite(relative).all() or np.any(relative <= 0):
            continue
        # With good initial map alignment use several estimates of the
        # first-frame range to reduce sensitivity to a single DEM sample.
        residual = map_z[idx] - relative
        if start == 0 and correlation >= .45:
            datum = np.median(residual[:20]) - residual[0]
        window = min(201, 2 * (len(idx) // 2) + 1)
        result[idx] = relative + median_filter(residual, size=window, mode="reflect")
    result -= datum
    # Blend the known initial height into the low-frequency range correction.
    result -= result[0] * np.maximum(0., 1. - np.arange(len(result)) / 32.)
    return result


def recover_nadir(paths, frame_ids, rotation, intrinsic, maps):
    """Return a sparse-support camera track or decline recovery on weak evidence."""
    from pyproj import Transformer
    from .geo import enu_to_geodetic

    if (len(paths) < 2 * _STEP or not np.isfinite(rotation).all() or rotation[2, 2] > -.999
            or not np.isfinite(intrinsic).all() or min(intrinsic[:2, 2]) <= 0 or intrinsic[0, 0] <= 0):
        return None, {"reason": "unsupported_geometry"}
    ids = np.asarray(frame_ids)
    if len(ids) != len(paths) or (np.diff(ids) <= 0).any():
        return None, {"reason": "invalid_frame_ids"}
    # Keep both sides of a timestamp discontinuity, avoiding interpolation over it.
    jumps = np.flatnonzero(np.diff(ids) > 2 * _STEP * np.median(np.diff(ids)))
    indices = np.unique(np.r_[np.arange(0, len(paths), _STEP), jumps, jumps + 1, len(paths) - 1])
    lon, lat, _ = enu_to_geodetic([[0, 0, 0], [100, 0, 0], [0, 100, 0]], maps.origin).T
    x, y = Transformer.from_crs(4326, maps.dom_crs, always_xy=True).transform(lon, lat)
    pixels = np.stack((~maps.dom_transform) * (x, y), axis=1) - .5
    origin = pixels[0]
    projection = (pixels[1:] - origin).T / 100.
    if not np.isfinite(pixels).all():
        return None, {"reason": "invalid_map_projection"}

    def ground(pixel):
        # GeoElevationQuery normally clamps indices to the DEM boundary.
        # A clamped or nodata pixel cannot provide a metric height anchor.
        dem = maps.geo_elev.dem_src
        x, y = maps.dom_transform * (np.rint(pixel) + .5)
        row, col = dem.index(x, y)
        if not (0 <= row < dem.height and 0 <= col < dem.width):
            return np.nan
        value = maps.geo_elev.dem_data[row, col]
        if not np.isfinite(value) or value == dem.nodata:
            return np.nan
        return maps.geo_elev.enu_3d_from_dom(*pixel, maps.dom_transform)[2]

    agl = -ground(origin)
    focal = intrinsic[0, 0] * _WIDTH / (2 * intrinsic[0, 2])
    if not np.isfinite(agl) or agl <= 0:
        return None, {"reason": "invalid_initial_agl"}
    rgb = maps.dom_image.numpy()
    dom = np.empty(rgb.shape[1:], np.uint8)
    for i in range(0, len(dom), 512):
        dom[i:i + 512] = cv2.cvtColor(rgb[:, i:i + 512].transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
    try:
        images = [_read(paths[i]) for i in indices]
    except OSError as exc:
        return None, {"reason": "keyframe_read_failed", "error": str(exc)}
    result, info = _track(images, ids[indices], dom, origin, projection, rotation[:2, :2] * agl / focal)
    if result is None:
        return None, dict(info, reason="weak_registration")
    positions, scales, motions, gaps, support = result
    pixels = origin + positions @ projection.T
    z = scales * focal + np.array([ground(p) for p in pixels])
    # Keep invalid samples out of the median filter and mark them unsupported
    # in the output even when adjacent valid keyframes supply a filter value.
    inside = ((pixels >= 0) & (pixels < dom.shape[::-1])).all(axis=1)
    usable = inside & np.isfinite(z)
    if not usable[0] or usable.sum() < 2:
        return None, dict(info, reason="insufficient_map_coverage")
    if not usable.all():
        z[~usable] = np.interp(np.flatnonzero(~usable), np.flatnonzero(usable), z[usable])
    # The map and synthetic renderer may have a constant vertical datum offset.
    z = _relative_height(z - z[0], scales, motions, gaps, focal, info["initial_correlation"])
    samples = np.column_stack((positions, z))
    n = np.arange(len(paths))
    trajectory = np.column_stack([np.interp(n, indices, axis) for axis in samples.T])
    valid = support & usable & np.isfinite(samples).all(axis=1)
    trajectory[np.interp(n, indices, valid.astype(float)) < 1] = np.nan
    info["supported_frames"] = int(np.isfinite(trajectory).all(1).sum())
    if info["supported_frames"] == 0:
        return None, dict(info, reason="no_supported_frames")
    return trajectory, dict(info, reason="ok")
