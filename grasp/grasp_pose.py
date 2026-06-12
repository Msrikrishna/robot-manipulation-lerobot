"""
3D grasp pose computation from pixel + depth.

Given:
  - A detected book mask (from detect_books_grounded_sam.py)
  - A depth map (from Depth Anything V2)
  - Camera intrinsics (grasp/camera_intrinsics.yaml)
  - Hand-eye transform T_gripper_camera (grasp/T_gripper_camera.yaml)
  - Current joint angles -> FK -> T_base_gripper

Computes a 4x4 desired EE pose in the robot base frame for grasping.

Usage as library:
    from grasp.grasp_pose import GraspPoseComputer
    gpc = GraspPoseComputer("grasp/camera_intrinsics.yaml",
                             "grasp/T_gripper_camera.yaml",
                             "grasp/so101-urdf/so101_new_calib.urdf")
    T_base_ee = gpc.compute(mask, depth_m, joint_angles_deg, angle_deg)
"""

import os
import sys
import numpy as np
import yaml
import cv2

LEROBOT_PATH = os.path.join(os.path.dirname(__file__), "..", "lerobot-MakerMods", "src")
sys.path.insert(0, LEROBOT_PATH)


def load_intrinsics(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    cm = d["camera_matrix"]
    K = np.array(cm["rows"], dtype=np.float64)
    dist = np.array(d["dist_coeffs"], dtype=np.float64)
    return K, dist


def load_T_gripper_camera(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    return np.array(d["T_gripper_camera"], dtype=np.float64)


def pixel_to_camera(px, py, depth_m, K):
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    X = (px - cx) * depth_m / fx
    Y = (py - cy) * depth_m / fy
    Z = depth_m
    return np.array([X, Y, Z], dtype=np.float64)


def top_down_pose(position_base, yaw_rad):
    """
    Build a 4x4 pose matrix: gripper pointing straight down, yaw around Z.
    This assumes the robot's base frame has Z pointing up.
    """
    # Rotation: X along gripper open direction, Z pointing down into table
    # Gripper open axis = [cos(yaw), sin(yaw), 0] in base XY plane
    # Approach axis = [0, 0, -1] (down)
    # Y = approach x X
    x_axis = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    y_axis = np.cross(z_axis, x_axis)

    T = np.eye(4)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = position_base
    return T


class GraspPoseComputer:
    def __init__(self, intrinsics_yaml, handeye_yaml, urdf_path,
                 hover_z_m=0.12, grasp_z_m=0.0):
        """
        hover_z_m: height above the grasp point for pre-grasp hover (meters in base frame Z)
        grasp_z_m: Z offset at actual grasp (0 = grasp at detected depth)
        """
        self.K, self.dist = load_intrinsics(intrinsics_yaml)
        self.T_gripper_camera = load_T_gripper_camera(handeye_yaml)

        from lerobot.model.kinematics import RobotKinematics
        self.kin = RobotKinematics(urdf_path, target_frame_name="gripper_frame_link")

        self.hover_z_m = hover_z_m
        self.grasp_z_m = grasp_z_m

    def compute(self, mask: np.ndarray, depth_map: np.ndarray,
                joint_angles_deg: np.ndarray, book_angle_deg: float):
        """
        Args:
            mask: bool array (H, W) — book pixel mask
            depth_map: float array (H, W) — metric depth in meters (from DA2)
            joint_angles_deg: current arm joint positions (degrees), used for FK
            book_angle_deg: book spine angle from cv2.minAreaRect (degrees)

        Returns:
            dict with keys:
              T_hover: 4x4 pre-grasp pose (base frame)
              T_grasp: 4x4 grasp pose (base frame)
              p_base: 3D grasp point in base frame (meters)
              p_camera: 3D grasp point in camera frame (meters)
        """
        # Grasp pixel = mask centroid
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("Empty mask — no grasp point")
        px = float(np.mean(xs))
        py = float(np.mean(ys))

        # Median depth inside mask (robust to noise)
        depth_vals = depth_map[ys, xs]
        depth_m = float(np.median(depth_vals[depth_vals > 0]))

        # 3D in camera frame
        p_cam = pixel_to_camera(px, py, depth_m, self.K)

        # Transform: camera -> gripper
        p_gripper = self.T_gripper_camera[:3, :3] @ p_cam + self.T_gripper_camera[:3, 3]

        # Transform: gripper -> base via FK
        T_base_gripper = self.kin.forward_kinematics(joint_angles_deg)
        p_base = T_base_gripper[:3, :3] @ p_gripper + T_base_gripper[:3, 3]

        # Build grasp orientation
        yaw_rad = np.deg2rad(book_angle_deg)
        T_grasp = top_down_pose(p_base + np.array([0, 0, self.grasp_z_m]), yaw_rad)
        T_hover = top_down_pose(p_base + np.array([0, 0, self.hover_z_m]), yaw_rad)

        return {
            "T_grasp": T_grasp,
            "T_hover": T_hover,
            "p_base": p_base,
            "p_camera": p_cam,
            "grasp_pixel": (px, py),
            "depth_m": depth_m,
        }

    def print_debug(self, result):
        p = result["p_base"]
        print(f"Grasp pixel:  ({result['grasp_pixel'][0]:.1f}, {result['grasp_pixel'][1]:.1f})")
        print(f"Depth:        {result['depth_m']:.3f} m")
        print(f"Camera frame: {result['p_camera']}")
        print(f"Base frame:   x={p[0]:.3f}  y={p[1]:.3f}  z={p[2]:.3f}  (meters)")
        print("T_grasp:\n", np.array2string(result["T_grasp"], precision=4, suppress_small=True))
