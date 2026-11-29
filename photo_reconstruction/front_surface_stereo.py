"""Calibrated plane-sweep stereo for overlapping photographs of a common surface."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Surface:
    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    colors: np.ndarray
    texture: np.ndarray
    reference: str
    coverage: float
    anchor_error: float


def _gray_features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return gray - 0.8 * cv2.GaussianBlur(gray, (0, 0), 3)


def reconstruct(image_dir, cameras, tracks):
    """Return a measured surface for a common-facing image set, or defer to full-scene fusion."""
    if not 3 <= len(cameras) <= 12 or any(
        c.model_name not in {"SIMPLE_RADIAL", "RADIAL", "PINHOLE", "SIMPLE_PINHOLE", "OPENCV"}
        for c in cameras.values()
    ):
        return None
    ids = {n: {t["point3D_id"] for t in tracks.get(n, [])} for n in cameras}
    ref = max(cameras, key=lambda n: sum(len(ids[n] & ids[m]) for m in cameras if m != n))
    # A single reference surface must also represent the other views. A walk
    # along a street can have parallel optical axes with little common area.
    if any(len(ids[n] & ids[ref]) < max(30, 0.25 * len(ids[n])) for n in cameras):
        return None
    cam = cameras[ref]
    if any(cam.optical_axis @ c.optical_axis < 0.68 for c in cameras.values()):
        return None
    anchors = np.array([t["xyz"] for t in tracks.get(ref, [])])
    if len(anchors) < 60:
        return None
    xyz = anchors @ cam.T_cam_world[:3, :3].T + cam.T_cam_world[:3, 3]
    z = xyz[:, 2]
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (z > 0)]
    if len(xyz) < 60:
        return None
    near, far = np.percentile(xyz[:, 2], [1, 99]) * [0.93, 1.07]
    typical = np.median(xyz[:, 2])
    others = [
        n
        for n in cameras
        if n != ref
        and len(ids[ref] & ids[n]) >= 30
        and 0.025 < np.linalg.norm(cam.camera_center - cameras[n].camera_center) / typical < 0.85
    ]
    others.sort(key=lambda n: len(ids[n] & ids[ref]), reverse=True)
    if len(others) < 2:
        return None

    def calibrated(name):
        c = cameras[name]
        raw = cv2.imread(str(image_dir / name))
        if raw is None or raw.shape[:2] != (c.height, c.width):
            return None
        distortion = np.zeros(8)
        distortion[: len(c.distortion)] = c.distortion
        rgb = cv2.cvtColor(cv2.undistort(raw, c.K, distortion), cv2.COLOR_BGR2RGB)
        ratio = min(1.0, 720 / max(rgb.shape[:2]))
        small = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        K = c.K.copy()
        K[0] *= small.shape[1] / c.width
        K[1] *= small.shape[0] / c.height
        return rgb, _gray_features(small), K

    reference = calibrated(ref)
    if reference is None:
        return None
    texture, target, K = reference
    invK = np.linalg.inv(K)
    sources = []
    for name in others[:4]:
        prepared = calibrated(name)
        if prepared is None:
            continue
        _, source, Ks = prepared
        relative = cameras[name].T_cam_world @ cam.T_world_cam
        sources.append(
            (source, Ks @ relative[:3, :3] @ invK, np.outer(Ks @ relative[:3, 3], invK[2]))
        )
    if len(sources) < 2:
        return None
    h, w = target.shape
    depths = 1 / np.linspace(1 / near, 1 / far, 96)
    best = np.full((h, w), np.inf, np.float32)
    index = np.zeros((h, w), np.uint8)
    for i, depth in enumerate(depths):
        costs = []
        for source, rotation, translation in sources:
            warp = cv2.warpPerspective(
                source,
                rotation + translation / depth,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderValue=-1000.0,
            )
            cost = cv2.boxFilter(np.abs(target - warp), -1, (7, 7))
            costs.append(cost)
        two = np.partition(costs, 1, axis=0)[:2]
        cost = two.mean(axis=0)
        update = cost < best
        index[update] = i
        best[update] = cost[update]

    filtered = cv2.medianBlur(index, 5)
    depth = depths[filtered]
    valid = (best < 8.0) & (filtered > 0) & (filtered < len(depths) - 1)
    # Check stereo depth against independent triangulated feature depths.
    pix = xyz @ K.T
    xx, yy = np.rint(pix[:, :2] / pix[:, 2:]).astype(int).T
    inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    xx, yy, zz = xx[inside], yy[inside], xyz[inside, 2]
    good = valid[yy, xx]
    if good.sum() < 40:
        return None
    error = np.median(np.abs(depth[yy[good], xx[good]] / zz[good] - 1))
    if error > 0.04 or valid.mean() < 0.35:
        return None

    yy, xx = np.mgrid[0:h:3, 0:w:3]
    sampled = depth[yy, xx].ravel()
    rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3) @ invK.T
    points = (rays * sampled[:, None]) @ cam.T_world_cam[:3, :3].T + cam.camera_center
    grid = np.arange(xx.size).reshape(xx.shape)
    a, b, c, d = (
        part.ravel() for part in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:])
    )
    faces = np.vstack([np.column_stack([a, c, b]), np.column_stack([b, c, d])])
    faces = faces[
        valid[yy, xx].ravel()[faces].all(axis=1)
        & (np.ptp(sampled[faces], axis=1) < 0.035 * sampled[faces].min(axis=1))
    ]
    if not len(faces):
        return None
    used, remap = np.unique(faces, return_inverse=True)
    u = (xx.ravel()[used] + 0.5) / w
    v = (yy.ravel()[used] + 0.5) / h
    colors = texture[(v * texture.shape[0]).astype(int), (u * texture.shape[1]).astype(int)] / 255.0
    return Surface(
        points[used],
        remap.reshape(-1, 3),
        np.column_stack([u, 1 - v]),
        colors,
        texture,
        ref,
        float(valid.mean()),
        float(error),
    )
