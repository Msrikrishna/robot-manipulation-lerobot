"""
Keyboard teleop for the SO101 gripper in Cartesian (base-frame) space.

Builds on move_to_point.py: each keypress nudges the end-effector by a fixed
step (default 1 cm) while preserving the current downward orientation.

Controls:
    Up arrow     -> +X  (forward)
    Down arrow   -> -X  (back)
    Left arrow   -> +Y  (left)
    Right arrow  -> -Y  (right)
    w            -> +Z  (up)
    s            -> -Z  (down)
    [ / ]        -> decrease / increase step size
    q or ESC     -> quit (releases torque so the arm goes limp)

Usage:
    python grasp/keyboard_teleop.py --port /dev/tty.usbmodem5B7B0166391
    python grasp/keyboard_teleop.py --port ... --step 2          # 2 cm per press
"""

import argparse
import sys
import os
import time
import termios
import tty
import numpy as np

LEROBOT_PATH = os.path.join(os.path.dirname(__file__), "..", "lerobot-MakerMods", "src")
sys.path.insert(0, LEROBOT_PATH)

URDF_PATH = os.path.join(os.path.dirname(__file__), "so101-urdf", "so101_new_calib.urdf")

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def get_current_joints(robot):
    obs = robot.get_observation()
    return np.array([obs[f"{n}.pos"] for n in JOINT_NAMES], dtype=np.float64)


def joints_to_action(joints):
    return {f"{n}.pos": float(joints[i]) for i, n in enumerate(JOINT_NAMES)}


def cartesian_jog(robot, kin, current_joints, axis, signed_dist, res, orient_weight,
                  step_delay=0.02):
    """Move the EE by signed_dist along one base-frame axis as a straight Cartesian
    line, re-solving IK at every `res`-meter sub-step (seeded from the previous
    solution). Returns (final_joints, p_target) where p_target is how far it
    actually got along the axis before either finishing or hitting a configuration
    where a clean axis-aligned step is no longer achievable (then it stops there).

    A sub-step is only accepted if the IK lands within `tol` of the intended
    axis-advanced point. tol is a small fraction of the sub-step, so the solver
    cannot satisfy the commanded axis by drifting/diving along the others (the
    "radial" behavior near singularities). When it can't step cleanly, we stop
    rather than execute a wrong-direction move."""
    n = max(1, int(round(abs(signed_dist) / res)))
    delta = signed_dist / n
    tol = max(0.0005, 0.25 * res)   # per-substep direction tolerance (~0.5mm at 2mm res)

    joints = current_joints.copy()
    T = kin.forward_kinematics(joints)
    p_start = T[:3, 3].copy()

    last_good = T[:3, 3].copy()
    for _ in range(n):
        T[axis, 3] += delta
        target = T[:3, 3].copy()
        cand = kin.inverse_kinematics(joints, T, orientation_weight=orient_weight)
        achieved = kin.forward_kinematics(cand)[:3, 3]
        if np.linalg.norm(achieved - target) > tol:
            # Can't move cleanly along this axis from here — stop at last good point.
            break
        joints = cand
        last_good = achieved.copy()
        robot.send_action(joints_to_action(joints))
        time.sleep(step_delay)

    moved = last_good[axis] - p_start[axis]
    return joints, last_good, moved


def read_key():
    """Read a single keypress (handles arrow-key escape sequences)."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":  # escape sequence (arrow keys) or bare ESC
            seq = sys.stdin.read(2)
            return {"[A": "up", "[B": "down", "[C": "right", "[D": "left"}.get(seq, "esc")
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="SO101 follower serial port")
    parser.add_argument("--robot_id", default="so101",
                        help="Calibration id (loads calibration/robots/so101_follower/<id>.json)")
    parser.add_argument("--step", type=float, default=1.0, help="Step size in cm per keypress")
    parser.add_argument("--res", type=float, default=0.002,
                        help="Cartesian sub-step resolution in meters. Each keypress is broken "
                             "into res-sized increments, each IK-solved, for a straight accurate "
                             "path. Default 0.002 = 2 mm. Smaller = smoother/slower.")
    parser.add_argument("--p_gain", type=int, default=32,
                        help="Servo proportional gain (default 32; LeRobot's soft default is 16). "
                             "Higher = stiffer, less gravity droop.")
    parser.add_argument("--i_gain", type=int, default=8,
                        help="Servo integral gain (default 8; LeRobot default is 0). Nonzero "
                             "eliminates steady-state gravity droop so the arm reaches its target.")
    parser.add_argument("--settle", type=float, default=0.4,
                        help="Seconds to wait after a jog before reading back position, so the "
                             "servos settle and the error readout is real (not mid-flight).")
    parser.add_argument("--orient_weight", type=float, default=0.05,
                        help="IK orientation constraint weight. Low (default) = position is "
                             "honored and Y/Z actually move; the gripper tilt is free to follow. "
                             "Raise toward 1.0 to hold orientation, but a 5-DOF arm then "
                             "sacrifices position (Y can freeze entirely).")
    args = parser.parse_args()

    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so101_follower.so101_follower import SO101Follower
    from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig

    kin = RobotKinematics(URDF_PATH, target_frame_name="gripper_frame_link")

    cfg = SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True,
                              disable_torque_on_disconnect=True)
    robot = SO101Follower(cfg)
    robot.connect()
    print("Connected.")

    # LeRobot configures the servos soft (P=16, I=0) which leaves a large permanent
    # gravity droop — the arm settles ~1cm below whatever you command and can never
    # climb when the step is smaller than the droop. Stiffen the position loop and
    # add an integral term so the arm actually reaches its target (kills the constant
    # offset and makes the error readout meaningful).
    for motor in robot.bus.motors:
        robot.bus.write("P_Coefficient", motor, args.p_gain)
        robot.bus.write("I_Coefficient", motor, args.i_gain)
        robot.bus.write("D_Coefficient", motor, 32)
    print(f"Servo gains set: P={args.p_gain} I={args.i_gain} D=32")

    step = args.step / 100.0  # cm -> m

    # axis -> (index, sign)
    moves = {
        "up":    (0, +1),   # +X forward
        "down":  (0, -1),   # -X back
        "left":  (1, +1),   # +Y left
        "right": (1, -1),   # -Y right
        "w":     (2, +1),   # +Z up
        "s":     (2, -1),   # -Z down
    }

    print(__doc__.split("Usage:")[0].split("Controls:")[1].strip())
    print(f"\nStep size: {step*100:.1f} cm. Ready.\n")

    try:
        while True:
            key = read_key()

            if key in ("q", "esc"):
                print("\nQuitting (releasing torque).")
                break
            if key == "[":
                step = max(0.001, step - 0.005)
                print(f"Step -> {step*100:.1f} cm")
                continue
            if key == "]":
                step += 0.005
                print(f"Step -> {step*100:.1f} cm")
                continue
            if key not in moves:
                continue

            axis, sign = moves[key]
            # Seed from the arm's ACTUAL measured pose every press, so a move that
            # doesn't fully execute (out of reach / tracking error) is never folded
            # forward — errors self-correct instead of accumulating.
            current_joints = get_current_joints(robot)
            requested = sign * step
            final_joints, p_target, moved = cartesian_jog(
                robot, kin, current_joints, axis, requested,
                res=args.res, orient_weight=args.orient_weight)

            axis_name = "XYZ"[axis]
            if abs(moved) < 0.2 * abs(requested):
                print(f"  blocked: can't move cleanly in {axis_name} from here "
                      f"(got {moved*100:+.1f}/{requested*100:+.1f} cm) — arm at a reach/singularity limit")
                continue

            # Let the servos settle before measuring. The position loop (and the
            # integral term) needs time to drive out gravity droop; reading
            # immediately samples the arm mid-flight and reports a false ~1cm error.
            time.sleep(args.settle)

            # Report supposed-vs-actual: read the arm back after moving and compare
            # the achieved EE position to where it should be.
            p_actual = kin.forward_kinematics(get_current_joints(robot))[:3, 3]
            err = p_actual - p_target
            err_mm = np.linalg.norm(err) * 1000
            if abs(moved) < 0.9 * abs(requested):
                print(f"  partial: moved {moved*100:+.1f} of {requested*100:+.1f} cm in {axis_name} "
                      f"(stopped at reach limit)")
            print(f"  target: x={p_target[0]:.3f} y={p_target[1]:.3f} z={p_target[2]:.3f} m")
            print(f"  actual: x={p_actual[0]:.3f} y={p_actual[1]:.3f} z={p_actual[2]:.3f} m")
            print(f"  error:  dx={err[0]*1000:+.1f} dy={err[1]*1000:+.1f} dz={err[2]*1000:+.1f} mm  "
                  f"(|err|={err_mm:.1f} mm)")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
