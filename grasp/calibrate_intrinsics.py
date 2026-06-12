"""
Camera intrinsics calibration using a checkerboard.

Usage:
    python grasp/calibrate_intrinsics.py --cam 0 --rows 6 --cols 9 --square_mm 25

Press SPACE to capture a frame, ESC to finish and solve.
Saves fx, fy, cx, cy, dist_coeffs to grasp/camera_intrinsics.yaml.
"""

import argparse
import sys
import cv2
import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0, help="Camera index")
    parser.add_argument("--rows", type=int, default=6, help="Inner corner rows")
    parser.add_argument("--cols", type=int, default=9, help="Inner corner cols")
    parser.add_argument("--square_mm", type=float, default=25.0, help="Square size in mm")
    parser.add_argument("--out", default="grasp/camera_intrinsics.yaml")
    parser.add_argument("--min_frames", type=int, default=15, help="Min captures before solving")
    args = parser.parse_args()

    board_size = (args.cols, args.rows)
    square_m = args.square_mm / 1000.0

    # 3D points for one board (Z=0 plane)
    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * square_m

    obj_points = []
    img_points = []

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.cam}")

    print(f"Board: {board_size}, square={args.square_mm}mm")
    print("SPACE = capture  |  ESC = solve & save  |  Q = quit")

    img_size = None
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]  # (w, h)

        found, corners = cv2.findChessboardCorners(gray, board_size, None)
        display = frame.copy()
        if found:
            corners2 = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            )
            cv2.drawChessboardCorners(display, board_size, corners2, found)

        n = len(obj_points)
        status = f"Captured: {n}  (need {args.min_frames} to solve)"
        cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        cv2.imshow("Calibration", display)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == 27:  # ESC
            if n >= args.min_frames:
                break
            else:
                print(f"Need at least {args.min_frames} captures, have {n}")
        elif key == ord(' '):
            if found:
                obj_points.append(objp)
                img_points.append(corners2)
                print(f"  Captured frame {len(obj_points)}")
            else:
                print("  Board not detected — move it into view")

    cap.release()
    cv2.destroyAllWindows()

    if len(obj_points) < args.min_frames:
        sys.exit(f"Not enough captures ({len(obj_points)}). Exiting.")

    print(f"\nSolving with {len(obj_points)} frames...")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    print(f"RMS reprojection error: {rms:.4f} px")
    print(f"fx={fx:.2f}  fy={fy:.2f}  cx={cx:.2f}  cy={cy:.2f}")

    data = {
        "rms_px": float(rms),
        "image_width": img_size[0],
        "image_height": img_size[1],
        "camera_matrix": {
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "rows": [[float(K[r, c]) for c in range(3)] for r in range(3)],
        },
        "dist_coeffs": dist.flatten().tolist(),
    }

    with open(args.out, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
