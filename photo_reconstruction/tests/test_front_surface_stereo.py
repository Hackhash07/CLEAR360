import cv2
import numpy as np

from photo_reconstruction.camera_model import PhoneCameraModel
from photo_reconstruction.front_surface_stereo import reconstruct


def test_textured_plane_recovers_depth_and_rejects_rotation_only(tmp_path):
    width, height = 240, 160
    focal, depth = 240, 4.0
    texture = np.random.default_rng(3).integers(0, 255, (height, width, 3), dtype=np.uint8)
    x, y = np.meshgrid(np.linspace(-1.2, 1.2, 15), np.linspace(-0.8, 0.8, 12))
    anchors = np.stack([x.ravel(), y.ravel(), np.full(x.size, depth)], axis=1)
    cameras, tracks = {}, {}
    for i, shift in enumerate([0, -0.4, 0.4]):
        name = f"{i}.png"
        camera = PhoneCameraModel(
            name, "PINHOLE", width, height, np.array([]), focal, focal, width / 2, height / 2
        )
        camera.T_world_cam[0, 3] = shift
        camera.T_cam_world[0, 3] = -shift
        cameras[name] = camera
        tracks[name] = [dict(point3D_id=j, xyz=point) for j, point in enumerate(anchors)]
        offset = np.float32([[1, 0, -focal * shift / depth], [0, 1, 0]])
        cv2.imwrite(str(tmp_path / name), cv2.warpAffine(texture, offset, (width, height)))

    surface = reconstruct(tmp_path, cameras, tracks)
    assert surface is not None
    assert surface.coverage > 0.65
    assert np.quantile(abs(surface.points[:, 2] - depth), 0.9) < 0.02
    assert len(surface.faces) > 3000
    assert np.all((surface.uv >= 0) & (surface.uv <= 1))

    for cam in cameras.values():
        cam.T_world_cam = cam.T_cam_world = np.eye(4)
    assert reconstruct(tmp_path, cameras, tracks) is None
