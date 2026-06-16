"""
Frame diagnostic: is the REAL arm moving in the base Cartesian frame or radially?

The kinematics model is provably Cartesian (a base-X command yields base-X motion
even when the arm is panned). If the physical arm instead moves radially, the
URDF model doesn't match the robot's calibration convention. This script settles
that on hardware.

It pans the arm to a NON-zero shoulder_pan (so radial != base-X), then commands a
pure +X base-frame move and reports the direction the model THINKS it moved vs the
direction the encoders say it ACTUALLY moved.

    Cartesian-correct  -> achieved direction ~ (1, 0, 0)
    Radial (mismatch)  -> achieved direction has a large Y component along the arm

Usage:
    python grasp/diag_frame.py --port /dev/tty.usbmodem5B7B0166391
"""

import argparse, sys, os, time
import numpy as np

LEROBOT_PATH = os.path.join(os.path.dirname(__file__), "..", "lerobot-MakerMods", "src")
sys.path.insert(0, LEROBOT_PATH)
URDF_PATH = os.path.join(os.path.dirname(__file__), "so101-urdf", "so101_new_calib.urdf")
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def joints(robot):
    obs = robot.get_observation()
    return np.array([obs[f"{n}.pos"] for n in JOINT_NAMES], dtype=np.float64)


def send(robot, q):
    robot.send_action({f"{n}.pos": float(q[i]) for i, n in enumerate(JOINT_NAMES)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--robot_id", default="so101")
    ap.add_argument("--pan", type=float, default=30.0, help="degrees to pan before the X test")
    ap.add_argument("--dist", type=float, default=0.03, help="base-X move distance (m)")
    args = ap.parse_args()

    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so101_follower.so101_follower import SO101Follower
    from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig

    kin = RobotKinematics(URDF_PATH, target_frame_name="gripper_frame_link")
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
    robot.connect()
    print("Connected.")

    # 1. Pan to a non-zero shoulder_pan so radial != base-X.
    q = joints(robot)
    q_pan = q.copy()
    q_pan[0] += args.pan
    print(f"Panning shoulder_pan by {args.pan:+.0f} deg ...")
    for a in np.linspace(0, 1, 25):
        send(robot, q + a * (q_pan - q))
        time.sleep(0.03)
    time.sleep(0.6)

    # 2. Measure pose, command pure +X in base frame.
    q0 = joints(robot)
    T0 = kin.forward_kinematics(q0)
    p0 = T0[:3, 3].copy()
    T1 = T0.copy()
    T1[0, 3] += args.dist  # base +X
    q1 = kin.inverse_kinematics(q0, T1, orientation_weight=0.05)
    p_model = kin.forward_kinematics(q1)[:3, 3]

    print(f"\nshoulder_pan now ~ {q0[0]:.1f} deg")
    print(f"commanding base +X by {args.dist*100:.0f} cm")
    print(f"MODEL predicts move dir: {np.round((p_model - p0)/np.linalg.norm(p_model-p0), 2)}")

    print("Moving ...")
    for a in np.linspace(0, 1, 25):
        send(robot, q0 + a * (q1 - q0))
        time.sleep(0.03)
    time.sleep(0.8)

    # 3. Read back actual achieved direction.
    p_actual = kin.forward_kinematics(joints(robot))[:3, 3]
    d = p_actual - p0
    if np.linalg.norm(d) > 1e-4:
        print(f"ACTUAL achieved move dir: {np.round(d/np.linalg.norm(d), 2)}  (|move|={np.linalg.norm(d)*100:.1f} cm)")
    print("\nIf MODEL and ACTUAL both ~ [1,0,0] -> Cartesian is fine on hardware.")
    print("If ACTUAL has a big Y term while MODEL is [1,0,0] -> calibration/URDF mismatch.")

    robot.disconnect()


if __name__ == "__main__":
    main()
