"""
Move the SO101 gripper by a delta offset from its current position in 3D space.

Usage:
    # Move 5cm forward, 3cm up:
    python grasp/move_to_point.py --port /dev/tty.usbmodem5AB01799231 --dx 5 --dz 3

    # Move 10cm left:
    python grasp/move_to_point.py --port ... --dy 10

    # Dry run (print IK result, don't move):
    python grasp/move_to_point.py --port ... --dx 5 --dz 3 --dry_run

Deltas are in cm in the robot base frame:
    dx = forward/back   dy = left/right   dz = up/down

Orientation (gripper pointing down) is preserved from the current pose.
"""

import argparse
import sys
import os
import time
import numpy as np

LEROBOT_PATH = os.path.join(os.path.dirname(__file__), "..", "lerobot-MakerMods", "src")
sys.path.insert(0, LEROBOT_PATH)

URDF_PATH = os.path.join(os.path.dirname(__file__), "so101-urdf", "so101_new_calib.urdf")


def get_current_joints(robot):
    obs = robot.get_observation()
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    return np.array([obs[f"{n}.pos"] for n in joint_names], dtype=np.float64)


def joints_to_action(joints):
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    return {f"{n}.pos": float(joints[i]) for i, n in enumerate(names)}


def move_to_joints(robot, target_joints, current_joints, steps=30, step_delay=0.05):
    for i in range(1, steps + 1):
        alpha = i / steps
        interp = current_joints + alpha * (target_joints - current_joints)
        robot.send_action(joints_to_action(interp))
        time.sleep(step_delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="SO101 follower serial port")
    parser.add_argument("--robot_id", default="so101", help="Calibration id (loads calibration/robots/so101_follower/<id>.json)")
    parser.add_argument("--dx", type=float, default=0.0, help="Delta X in cm (forward/back)")
    parser.add_argument("--dy", type=float, default=0.0, help="Delta Y in cm (left/right)")
    parser.add_argument("--dz", type=float, default=0.0, help="Delta Z in cm (up/down)")
    parser.add_argument("--steps", type=int, default=30, help="Interpolation steps")
    parser.add_argument("--step_delay", type=float, default=0.05, help="Seconds between steps")
    parser.add_argument("--dry_run", action="store_true", help="Print IK result, don't move")
    args = parser.parse_args()

    # CLI deltas are in cm; convert to meters for kinematics
    args.dx /= 100.0
    args.dy /= 100.0
    args.dz /= 100.0

    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so101_follower.so101_follower import SO101Follower
    from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig

    kin = RobotKinematics(URDF_PATH, target_frame_name="gripper_frame_link")

    cfg = SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True,
                              disable_torque_on_disconnect=False)
    robot = SO101Follower(cfg)
    robot.connect()
    print("Connected.")

    current_joints = get_current_joints(robot)
    print(f"Current joints (deg): {np.round(current_joints, 2)}")

    # FK to get current EE pose
    T_current = kin.forward_kinematics(current_joints)
    p_current = T_current[:3, 3].copy()
    print(f"Current EE:  x={p_current[0]:.3f}  y={p_current[1]:.3f}  z={p_current[2]:.3f}  (m)")

    # Apply delta to position, keep current orientation
    T_target = T_current.copy()
    T_target[0, 3] += args.dx
    T_target[1, 3] += args.dy
    T_target[2, 3] += args.dz
    p_target = T_target[:3, 3]
    print(f"Target EE:   x={p_target[0]:.3f}  y={p_target[1]:.3f}  z={p_target[2]:.3f}  (m)")
    print(f"Delta:       dx={args.dx:+.3f}  dy={args.dy:+.3f}  dz={args.dz:+.3f}  (m)")

    # Solve IK seeded from current joints
    target_joints = kin.inverse_kinematics(current_joints, T_target)

    # Verify
    T_check = kin.forward_kinematics(target_joints)
    pos_err = np.linalg.norm(T_check[:3, 3] - p_target)
    print(f"IK solution (deg): {np.round(target_joints, 2)}")
    print(f"IK position error: {pos_err*1000:.2f} mm")

    if pos_err > 0.02:
        print(f"WARNING: IK error {pos_err*100:.1f} cm — target may be out of reach")

    if args.dry_run:
        print("Dry run — not moving.")
        robot.disconnect()
        return

    print(f"\nMoving in {args.steps} steps ({args.steps * args.step_delay:.1f}s)...")
    move_to_joints(robot, target_joints, current_joints, args.steps, args.step_delay)
    print("Done.")
    robot.disconnect()


if __name__ == "__main__":
    main()
