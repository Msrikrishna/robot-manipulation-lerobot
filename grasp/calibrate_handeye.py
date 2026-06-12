"""
Hand-eye calibration for eye-in-hand setup (camera mounted on gripper).

Procedure:
  1. Fix a checkerboard flat on the table.
  2. Move the arm to N different poses (covering tilt/rotation variety).
  3. At each pose, press SPACE to capture:
     - Current joint angles -> FK -> T_base_gripper
     - Checkerboard detection -> T_camera_board
  4. Press ESC when done (need >= 10 poses). Solves for T_gripper_camera.

Usage:
    python grasp/calibrate_handeye.py \
        --intrinsics grasp/camera_intrinsics.yaml \
        --urdf grasp/so101_new_calib.urdf \
        --port /dev/tty.usbmodem5AB01799231 \
        --cam 0 --rows 6 --cols 9 --square_mm 25

Saves T_gripper_camera (4x4) to grasp/T_gripper_camera.yaml.
"""

import argparse
import sys
import os
import cv2
import numpy as np
import yaml

LEROBOT_PATH = os.path.join(os.path.dirname(__file__), "..", "lerobot-MakerMods", "src")
sys.path.insert(0, LEROBOT_PATH)


def load_intrinsics(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    cm = d["camera_matrix"]
    K = np.array(cm["rows"], dtype=np.float64)
    dist = np.array(d["dist_coeffs"], dtype=np.float64)
    return K, dist


def get_joint_positions(robot):
    obs = robot.get_observation()
    keys = [k for k in obs if k.endswith(".pos")]
    keys_sorted = sorted(keys)
    return np.array([obs[k] for k in keys_sorted], dtype=np.float64)


def mat_to_rvec_tvec(T):
    R = T[:3, :3]
    t = T[:3, 3]
    rvec, _ = cv2.Rodrigues(R)
    return rvec, t.reshape(3, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--intrinsics", default="grasp/camera_intrinsics.yaml")
    parser.add_argument("--urdf", default="grasp/so101-urdf/so101_new_calib.urdf")
    parser.add_argument("--port", required=True, help="SO101 follower serial port")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--square_mm", type=float, default=25.0)
    parser.add_argument("--out", default="grasp/T_gripper_camera.yaml")
    parser.add_argument("--min_poses", type=int, default=10)
    args = parser.parse_args()

    K, dist = load_intrinsics(args.intrinsics)

    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so101_follower.so101_follower import SO101Follower, SO101FollowerConfig

    kin = RobotKinematics(args.urdf, target_frame_name="gripper_frame_link")

    cfg = SO101FollowerConfig(port=args.port, id="follower")
    robot = SO101Follower(cfg)
    robot.connect()
    print("Connected to SO101.")

    board_size = (args.cols, args.rows)
    square_m = args.square_mm / 1000.0
    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * square_m

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.cam}")

    R_gripper2base_list = []
    t_gripper2base_list = []
    R_target2cam_list = []
    t_target2cam_list = []

    print("Move arm to varied poses and press SPACE to capture. ESC to solve.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, board_size, None)
        display = frame.copy()
        if found:
            corners2 = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            )
            cv2.drawChessboardCorners(display, board_size, corners2, found)

        n = len(R_gripper2base_list)
        cv2.putText(display, f"Captured: {n}  SPACE=capture  ESC=solve",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2)
        cv2.imshow("Hand-Eye Calibration", display)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == 27:
            if n >= args.min_poses:
                break
            print(f"Need {args.min_poses} poses, have {n}")
        elif key == ord(' '):
            if not found:
                print("  Board not detected")
                continue

            # Board pose in camera frame
            ret2, rvec, tvec = cv2.solvePnP(objp, corners2, K, dist)
            if not ret2:
                print("  solvePnP failed")
                continue
            R_cb, _ = cv2.Rodrigues(rvec)

            # Gripper pose in base frame via FK
            joints = get_joint_positions(robot)
            T_base_gripper = kin.forward_kinematics(joints)
            R_gb = T_base_gripper[:3, :3]
            t_gb = T_base_gripper[:3, 3].reshape(3, 1)

            R_gripper2base_list.append(R_gb)
            t_gripper2base_list.append(t_gb)
            R_target2cam_list.append(R_cb)
            t_target2cam_list.append(tvec)
            print(f"  Captured pose {len(R_gripper2base_list)}")

    cap.release()
    cv2.destroyAllWindows()
    robot.disconnect()

    if len(R_gripper2base_list) < args.min_poses:
        sys.exit("Not enough poses. Exiting.")

    print(f"\nSolving hand-eye with {len(R_gripper2base_list)} poses...")
    R_gc, t_gc = cv2.calibrateHandEye(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )

    T_gripper_camera = np.eye(4)
    T_gripper_camera[:3, :3] = R_gc
    T_gripper_camera[:3, 3] = t_gc.flatten()

    print("T_gripper_camera:")
    print(np.array2string(T_gripper_camera, precision=6, suppress_small=True))

    data = {
        "method": "TSAI",
        "num_poses": len(R_gripper2base_list),
        "T_gripper_camera": T_gripper_camera.tolist(),
    }
    with open(args.out, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
