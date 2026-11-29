"""Vehicle display mesh, vehicle coordinates and clearance geometry."""
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import numpy as np


class VehicleModel3D:
    """
    3D geometric model of the 2022 Hyundai Creta positioned at vehicle frame origin (0, 0, 0).
    Dimensions (metres):
      - Length: 4.30 m  (Y: -2.15 to +2.15)
      - Width:  1.79 m  (X: -0.895 to +0.895)
      - Total Width with Mirrors: 2.10 m (X: -1.05 to +1.05)
      - Height: 1.635 m (Z: 0.0 to 1.635)
      - Ground Clearance: 0.19 m
      - Wheelbase: 2.61 m (Front axle Y = +1.305, Rear axle Y = -1.305)
      - Track Width: 1.57 m (X = +/- 0.785)
      - Wheel Radius: 0.34 m
    """

    def __init__(self):
        self.half_width = 0.895
        self.half_length = 2.15
        self.height = 1.635
        self.ground_clearance = 0.19
        self.mirror_tip_x = 1.05
        self.mirror_y_bounds = (0.35, 0.45)
        self.mirror_z_bounds = (0.90, 1.10)

        # Composite clearance bounding boxes (body, left mirror, right mirror)
        self.body_box = (
            np.array([-self.half_width, -self.half_length, 0.0], dtype=np.float32),
            np.array([+self.half_width, +self.half_length, self.height], dtype=np.float32),
        )
        self.left_mirror_box = (
            np.array([-self.mirror_tip_x, self.mirror_y_bounds[0], self.mirror_z_bounds[0]], dtype=np.float32),
            np.array([-self.half_width, self.mirror_y_bounds[1], self.mirror_z_bounds[1]], dtype=np.float32),
        )
        self.right_mirror_box = (
            np.array([+self.half_width, self.mirror_y_bounds[0], self.mirror_z_bounds[0]], dtype=np.float32),
            np.array([+self.mirror_tip_x, self.mirror_y_bounds[1], self.mirror_z_bounds[1]], dtype=np.float32),
        )

    def get_mesh_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load the pearl-white Creta display mesh in vehicle coordinates."""
        import trimesh

        asset = Path(__file__).with_name("creta_2022_white.ply")
        mesh = trimesh.load_mesh(asset, process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32) / 255.0
        return vertices, faces, colors

    def get_clearance_envelope_lines(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate 3D line segments for the vehicle clearance safety envelope wireframe.
        Encloses the full vehicle body box plus the side wing mirror boxes.
        Returns:
            points: (P, 3) float32 coordinates for vispy visuals.Line (connect='segments')
            colors: (P, 4) float32 RGBA colors (electric cyan / neon aqua)
        """
        line_pts: List[np.ndarray] = []

        def add_box_wireframe(b_min: np.ndarray, b_max: np.ndarray):
            x0, y0, z0 = b_min
            x1, y1, z1 = b_max
            corners = np.array([
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],  # 0, 1, 2, 3 (bottom)
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],  # 4, 5, 6, 7 (top)
            ], dtype=np.float32)

            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),  # bottom square
                (4, 5), (5, 6), (6, 7), (7, 4),  # top square
                (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
            ]
            for i1, i2 in edges:
                line_pts.append(corners[i1])
                line_pts.append(corners[i2])

        # 1. Main body envelope box
        add_box_wireframe(self.body_box[0], self.body_box[1])

        # 2. Left side mirror box
        add_box_wireframe(self.left_mirror_box[0], self.left_mirror_box[1])

        # 3. Right side mirror box
        add_box_wireframe(self.right_mirror_box[0], self.right_mirror_box[1])

        points = np.vstack(line_pts)
        # Electric cyan color with 0.85 alpha
        colors = np.tile(np.array([0.0, 0.90, 1.00, 0.85], dtype=np.float32), (len(points), 1))
        return points, colors

    def get_axes_lines(self, length: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate coordinate axes lines at vehicle frame origin (0, 0, 0):
          +X (Right): Red
          +Y (Forward): Green
          +Z (Up): Blue
        """
        origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        pts = np.array([
            origin, [length, 0.0, 0.0],     # +X Red
            origin, [0.0, length, 0.0],     # +Y Green
            origin, [0.0, 0.0, length],     # +Z Blue
        ], dtype=np.float32)

        cols = np.array([
            [1.0, 0.2, 0.2, 1.0], [1.0, 0.2, 0.2, 1.0],
            [0.2, 0.9, 0.3, 1.0], [0.2, 0.9, 0.3, 1.0],
            [0.2, 0.5, 1.0, 1.0], [0.2, 0.5, 1.0, 1.0],
        ], dtype=np.float32)

        return pts, cols

    def get_ground_grid_lines(self, size: float = 15.0, step: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Construct a planar ground reference grid at Z = 0.
        """
        line_pts: List[np.ndarray] = []
        ticks = np.arange(-size, size + 1e-4, step, dtype=np.float32)

        for t in ticks:
            # Parallel to Y axis
            line_pts.append(np.array([t, -size, 0.0], dtype=np.float32))
            line_pts.append(np.array([t, +size, 0.0], dtype=np.float32))
            # Parallel to X axis
            line_pts.append(np.array([-size, t, 0.0], dtype=np.float32))
            line_pts.append(np.array([+size, t, 0.0], dtype=np.float32))

        pts = np.vstack(line_pts)
        cols = np.tile(np.array([0.22, 0.25, 0.32, 0.45], dtype=np.float32), (len(pts), 1))
        return pts, cols

    def compute_clearance_endpoints(
        self,
        obstacle_min: np.ndarray,
        obstacle_max: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Compute minimum Euclidean distance and exact contact points between the
        composite vehicle envelope (body + mirrors) and an axis-aligned obstacle box.
        """
        min_dist = float("inf")
        best_p_veh = np.zeros(3, dtype=np.float32)
        best_p_obs = np.zeros(3, dtype=np.float32)

        vehicle_boxes = [self.body_box, self.left_mirror_box, self.right_mirror_box]

        for b_min, b_max in vehicle_boxes:
            p_v, p_o, dist = self._box_to_box_closest_points(b_min, b_max, obstacle_min, obstacle_max)
            if dist < min_dist:
                min_dist = dist
                best_p_veh = p_v
                best_p_obs = p_o

        return best_p_veh, best_p_obs, float(min_dist)

    @staticmethod
    def _box_to_box_closest_points(
        box1_min: np.ndarray, box1_max: np.ndarray,
        box2_min: np.ndarray, box2_max: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute closest points between two 3D AABBs."""
        p1 = np.zeros(3, dtype=np.float32)
        p2 = np.zeros(3, dtype=np.float32)

        for i in range(3):
            if box1_max[i] < box2_min[i]:
                p1[i] = box1_max[i]
                p2[i] = box2_min[i]
            elif box2_max[i] < box1_min[i]:
                p1[i] = box1_min[i]
                p2[i] = box2_max[i]
            else:
                overlap_mid = 0.5 * (max(box1_min[i], box2_min[i]) + min(box1_max[i], box2_max[i]))
                p1[i] = overlap_mid
                p2[i] = overlap_mid

        dist = float(np.linalg.norm(p1 - p2))
        return p1, p2, dist
