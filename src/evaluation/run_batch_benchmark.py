"""
Multi-Quadrant Automated Benchmarking Suite (ISO 18646-2 Metrology)
===================================================================
Executes standardized multi-quadrant docking trial batteries, logs continuous
kinematic telemetry, generates trajectory visualization dashboards, and computes 
the comprehensive set of ISO 18646-2 metrological performance indicators:
- Position Accuracy (Ap) and Position Repeatability (Rp)
- Orientation Accuracy (Ao) and Orientation Repeatability (Ro)
- Radial Standard Deviation (Sl) and Angular Standard Deviation (So)
- Attained Barycenter Coordinates (x_bar, y_bar)

Key Improvements:
-----------------
1. Centralized Configuration: Reads defaults from `config.json`.
2. Strict Gazebo / Simulation Separation: Never falls back silently from
   Gazebo (`--gazebo`) to kinematic simulation or mixes runs.
3. Verified Gazebo Teleportation & Odometry Watchdog: Aborts immediately if
   Gazebo teleportation fails or odometry becomes stale/NaN.
4. True Geometric Symmetry & 720-Pose Full Grid Suite: Restores exact 135 deg
   diagonal symmetry in `report` suite and adds `--suite full` (720 poses).
5. Unified Arrival & Stationarity Criterion: Uses `check_docking_and_stationarity`.

Project: LIMO Offline Learning (CERV / Lab-STICC / ENIB).
Standards: ROS REP-103 & ISO 18646-2.
"""

from __future__ import annotations

import os
import sys
import time
import math
import csv
import json
import random
import shutil
import argparse
import collections
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.config import load_config, check_docking_and_stationarity, effective_speed_limits
from src.core.pioneer_nn import PioneerNN, recast_angle
from src.evaluation.data_logger import DataLogger
from calculus.calculate_iso_metrics import compute_iso_18646_metrics

try:
    import rclpy
    from src.ros2.limo_interface import LimoROS2Interface
    ROS2_AVAILABLE = True
except (ImportError, RuntimeError):
    ROS2_AVAILABLE = False
    LimoROS2Interface = None

_CFG = load_config()
_KIN = _CFG["kinematics"]
_DOCK = _CFG["docking_and_iso"]
_NET = _CFG["network_and_training"]

V_MAX = float(_KIN["v_max"])
W_MAX = float(_KIN["w_max"])
X_MAX = float(_KIN["x_max"])
Y_MAX = float(_KIN["y_max"])
HALF_TRACK_B = float(_KIN["half_track_b"])

DEFAULT_DIST_TOL = float(_DOCK["dist_tol"])
DEFAULT_ANGLE_TOL = float(_DOCK["angle_tol"])
DEFAULT_DWELL_TIME = float(_DOCK["dwell_time"])
DEFAULT_MAX_DURATION = float(_DOCK["max_duration"])


def compute_se2_distance(dx: float, dy: float, dtheta: float, b: float = HALF_TRACK_B) -> Tuple[float, float]:
    """
    Computes Euclidean Cartesian distance and SE(2) composite pose distance.
    """
    d_xy = math.hypot(dx, dy)
    d_pose = math.hypot(d_xy, b * dtheta)
    return d_xy, d_pose


# 1. Canonical ISO Test Suite (8 reference trials - 2 per quadrant)
CANONICAL_TEST_SCENARIOS = [
    ("Test 1 - Q1 Frontal",    2.0,  2.0,  0.0,            1),
    ("Test 2 - Q1 Lateral",    1.5,  2.5, -math.pi / 2,    1),
    ("Test 3 - Q2 Frontal",   -2.0,  2.0,  0.0,            2),
    ("Test 4 - Q2 Lateral",   -2.5,  1.5, -math.pi / 2,    2),
    ("Test 5 - Q3 Reverse",   -2.0, -2.0,  math.pi,        3),
    ("Test 6 - Q3 Lateral",   -1.5, -2.5,  math.pi / 2,    3),
    ("Test 7 - Q4 Lateral",    2.0, -2.0, -math.pi / 2,    4),
    ("Test 8 - Q4 Reverse",    2.5, -1.5,  math.pi,        4),
]

# 2. Extended Test Battery (20 systematic trials - 5 per quadrant)
EXTENDED_TEST_SCENARIOS = [
    ("Test 01 - Q1 Short Frontal",   1.0,  0.8,  0.0,                 1),
    ("Test 02 - Q1 Medium Frontal",  2.0,  2.0,  0.0,                 1),
    ("Test 03 - Q1 Medium Lateral",  1.5,  2.5, -round(math.pi/2, 3), 1),
    ("Test 04 - Q1 Medium Oblique",  2.2,  1.2,  round(math.pi/4, 3), 1),
    ("Test 05 - Q1 Long Reverse",    3.0,  1.5,  round(math.pi, 3),   1),

    ("Test 06 - Q2 Short Frontal",  -1.0,  0.8,  0.0,                 2),
    ("Test 07 - Q2 Medium Frontal", -2.0,  2.0,  0.0,                 2),
    ("Test 08 - Q2 Medium Lateral", -2.5,  1.5, -round(math.pi/2, 3), 2),
    ("Test 09 - Q2 Medium Oblique", -2.2,  1.2, -round(math.pi/4, 3), 2),
    ("Test 10 - Q2 Long Oblique",   -3.0,  2.0,  round(math.pi/4, 3), 2),

    ("Test 11 - Q3 Short Reverse",  -1.0, -0.8,  round(math.pi, 3),   3),
    ("Test 12 - Q3 Medium Reverse", -2.0, -2.0,  round(math.pi, 3),   3),
    ("Test 13 - Q3 Medium Lateral", -1.5, -2.5,  round(math.pi/2, 3), 3),
    ("Test 14 - Q3 Medium Oblique", -2.2, -1.2,  round(3*math.pi/4, 3), 3),
    ("Test 15 - Q3 Long Frontal",   -3.0, -1.8,  0.0,                 3),

    ("Test 16 - Q4 Short Lateral",   1.0, -0.8, -round(math.pi/2, 3), 4),
    ("Test 17 - Q4 Medium Lateral",  2.0, -2.0, -round(math.pi/2, 3), 4),
    ("Test 18 - Q4 Medium Reverse",  2.5, -1.5,  round(math.pi, 3),   4),
    ("Test 19 - Q4 Medium Oblique",  2.2, -1.2, -round(math.pi/4, 3), 4),
    ("Test 20 - Q4 Long Oblique",    3.0, -1.8, -round(3*math.pi/4, 3), 4),
]

# 3. Report Test Suite at 1.5 m (4 symmetric diagonal poses + 4 on-axis poses).
#    Diagonals at ±135°: (1.5, 1.5) and (1.5, -1.5) face the centre, (-1.5, -1.5)
#    and (-1.5, 1.5) have their back to the centre; on-axis poses at 90° to the axis.
REPORT_TEST_SCENARIOS = [
    ("Pose 1 - Diag Q1 (1.5, 1.5) facing centre (-135°)",   1.5,  1.5, -3.0 * math.pi / 4.0, 1),
    ("Pose 2 - Diag Q4 (1.5, -1.5) facing centre (135°)",   1.5, -1.5,  3.0 * math.pi / 4.0, 4),
    ("Pose 3 - Diag Q3 (-1.5, -1.5) back to centre (-135°)", -1.5, -1.5, -3.0 * math.pi / 4.0, 3),
    ("Pose 4 - Diag Q2 (-1.5, 1.5) back to centre (135°)",  -1.5,  1.5,  3.0 * math.pi / 4.0, 2),
    ("Pose 5 - Axis +X (1.5, 0) at 90°",                     1.5,  0.0,  math.pi / 2.0,       1),
    ("Pose 6 - Axis -X (-1.5, 0) at -90°",                  -1.5,  0.0, -math.pi / 2.0,       2),
    ("Pose 7 - Axis +Y (0, 1.5) at 0°",                      0.0,  1.5,  0.0,                 1),
    ("Pose 8 - Axis -Y (0, -1.5) at 180°",                   0.0, -1.5,  math.pi,             4),
]


# 4. ISO 18646-2 path scenarios (6th element = ordered list of command poses).
#    The ISO 18646-2 extract specifies "a straight path, a rectangular path and a
#    composite path" without dimensions; the composite path is not implemented
#    because its geometry is not defined in the available text.
ISO_PATH_SCENARIOS = [
    ("ISO Straight Path (1.5 m)", -1.5, 0.0, 0.0, 2, [[0.0, 0.0, 0.0]]),
    ("ISO Rectangular Path (1.5 m x 1.5 m)", 0.0, 0.0, 0.0, 1, [
        [1.5, 0.0, math.pi / 2.0],
        [1.5, 1.5, math.pi],
        [0.0, 1.5, -math.pi / 2.0],
        [0.0, 0.0, 0.0],
    ]),
]
# Default ISO suite: straight path + rectangular path + the 8 poses at 1.5 m.
ISO_TEST_SCENARIOS = ISO_PATH_SCENARIOS + [s + ([[0.0, 0.0, 0.0]],) for s in REPORT_TEST_SCENARIOS]


def normalize_scenario(s: Tuple[Any, ...]) -> Dict[str, Any]:
    """(name, x0, y0, th0, quadrant[, targets]) -> dict; default target = dock (0, 0, 0)."""
    targets = [list(t) for t in s[5]] if len(s) > 5 else [[0.0, 0.0, 0.0]]
    return {"name": s[0], "x0": s[1], "y0": s[2], "th0": s[3], "quadrant": s[4], "targets": targets}


def build_full_720_scenarios() -> List[Tuple[str, float, float, float, int]]:
    """
    Constructs the exhaustive 720-pose multi-radius, multi-azimuth, multi-heading
    evaluation grid (6 radii x 12 azimuths x 10 initial headings = 720 poses).
    """
    scenarios: List[Tuple[str, float, float, float, int]] = []
    idx = 0
    for r in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for ang_deg in range(0, 360, 30):
            x0 = round(r * math.cos(math.radians(ang_deg)), 4)
            y0 = round(r * math.sin(math.radians(ang_deg)), 4)
            if x0 >= 0 and y0 >= 0:
                quad = 1
            elif x0 < 0 and y0 >= 0:
                quad = 2
            elif x0 < 0 and y0 < 0:
                quad = 3
            else:
                quad = 4
            for th_deg in range(0, 360, 36):
                idx += 1
                th0 = recast_angle(math.radians(th_deg))
                scenarios.append((f"Grid720_{idx:03d}_r{r:.1f}_a{ang_deg}_th{th_deg}", x0, y0, th0, quad))
    return scenarios


def _target_label(target: List[float]) -> str:
    return f"({target[0]:.2f}, {target[1]:.2f}, {math.degrees(target[2]):.0f}°)"


def run_simulated_benchmark_run(
    model: PioneerNN,
    x0: float,
    y0: float,
    th0: float,
    run_name: str,
    target: List[float] = [0.0, 0.0, 0.0],
    max_duration: float = DEFAULT_MAX_DURATION,
    dist_tol: float = DEFAULT_DIST_TOL,
    angle_tol: float = DEFAULT_ANGLE_TOL,
    dwell_time_required: float = DEFAULT_DWELL_TIME,
    output_dir: str = "data/evaluation/batch_run",
    output_images_dir: Optional[str] = None,
    save_session_plot: bool = True,
    save_csv: bool = True,
    cfg: Optional[Dict[str, Any]] = None,
    targets: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """
    Executes a single benchmark run under 20 Hz closed-loop kinematic simulation.

    `targets` is the ordered list of command poses visited by the run (a path);
    by default a single command pose `target`. At every intermediate command pose
    the robot must stay docked and stationary for `iso_protocol.waypoint_settle_time`
    before its attained pose is measured; at the last one, for `dwell_time_required`.
    The attained pose here is the exact simulated state.
    """
    cfg = cfg or load_config()
    dt = float(cfg["kinematics"]["dt"])
    _, v_max_eff, w_max_eff = effective_speed_limits(cfg)
    win_n = int(cfg["docking_and_iso"]["window_samples"])
    settle_time = float(cfg["iso_protocol"]["waypoint_settle_time"])
    max_steps = int(max_duration / dt)
    targets = [list(t) for t in (targets or [target])]

    logger = DataLogger()
    x, y, th = float(x0), float(y0), float(th0)
    success = True
    elapsed = 0.0
    dwell_timer = 0.0
    step_global = 0
    measurements: List[Dict[str, Any]] = []

    for k, tgt in enumerate(targets):
        hold_time = dwell_time_required if k == len(targets) - 1 else settle_time
        pos_window: collections.deque[Tuple[float, float, float, float]] = collections.deque(maxlen=win_n)
        dwell_timer = 0.0
        leg_ok = False

        for leg_step in range(max_steps):
            elapsed = step_global * dt
            dx = tgt[0] - x
            dy = tgt[1] - y
            thr = recast_angle(th)
            e_theta = recast_angle(th - tgt[2])

            dist_xy, _ = compute_se2_distance(dx, dy, e_theta)

            x_target_robot = dx * math.cos(thr) + dy * math.sin(thr)
            y_target_robot = -dx * math.sin(thr) + dy * math.cos(thr)

            in_0 = max(-1.0, min(1.0, x_target_robot / X_MAX))
            in_1 = max(-1.0, min(1.0, y_target_robot / Y_MAX))
            in_2 = max(-1.0, min(1.0, e_theta / math.pi))

            cost = in_0 ** 2 + in_1 ** 2 + in_2 ** 2

            cmd_raw = model([in_0, in_1, in_2])
            out_v = float(cmd_raw[0])
            out_w = float(cmd_raw[1])

            if not (math.isfinite(out_v) and math.isfinite(out_w)):
                v_cmd, w_cmd = 0.0, 0.0
            else:
                v_cmd = max(-v_max_eff, min(v_max_eff, out_v * v_max_eff))
                w_cmd = max(-w_max_eff, min(w_max_eff, out_w * w_max_eff))

            pos_window.append((elapsed, x, y, th))
            in_dock_envelope, is_stationary = check_docking_and_stationarity(
                dist_xy=dist_xy,
                e_theta=e_theta,
                v_cmd=v_cmd,
                w_cmd=w_cmd,
                pos_window=pos_window,
                dist_tol=dist_tol,
                angle_tol=angle_tol,
                cfg=cfg,
            )

            if leg_step >= win_n and in_dock_envelope and is_stationary:
                dwell_timer += dt
                if dwell_timer >= hold_time:
                    leg_ok = True
                    logger.log(position=[x, y, th], target=tgt, command=[v_cmd, w_cmd], grad=[0.0, 0.0], cost=cost, sim_time=elapsed)
                    step_global += 1
                    break
            else:
                dwell_timer = 0.0

            if save_csv:
                logger.log(position=[x, y, th], target=tgt, command=[v_cmd, w_cmd], grad=[0.0, 0.0], cost=cost, sim_time=elapsed)

            x += v_cmd * math.cos(th) * dt
            y += v_cmd * math.sin(th) * dt
            th = recast_angle(th + w_cmd * dt)
            step_global += 1

        measurements.append({
            "point_index": k, "target": tgt, "reached": leg_ok, "source": "kinematic_state",
            "x": x, "y": y, "theta": th, "x_odom": x, "y_odom": y, "theta_odom": th,
        })
        if not leg_ok:
            success = False
            break

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        img_dir = output_images_dir if output_images_dir else output_dir
        os.makedirs(img_dir, exist_ok=True)

        slug = run_name.lower().replace(" ", "_").replace("-", "").replace("__", "_")
        csv_path = os.path.join(output_dir, f"{slug}.csv")
        png_path = os.path.join(img_dir, f"{slug}.png")
        logger.save(csv_path)
        if save_session_plot:
            logger.save_plot(png_path)

    final_tgt = targets[-1]
    err_dist = math.hypot(x - final_tgt[0], y - final_tgt[1])
    err_theta = abs(recast_angle(th - final_tgt[2]))
    err_pose = math.hypot(err_dist, HALF_TRACK_B * err_theta)

    return {
        "name": run_name,
        "success": success,
        "elapsed": elapsed,
        "dwell_verified_sec": dwell_timer,
        "xf": x,
        "yf": y,
        "thf": th,
        "err_dist": err_dist,
        "err_theta": err_theta,
        "err_pose": err_pose,
        "start_measured": [float(x0), float(y0), float(th0)],
        "measurements": measurements,
    }


def run_gazebo_benchmark_run(
    robot: Any,
    model: PioneerNN,
    x0: float,
    y0: float,
    th0: float,
    run_name: str,
    target: List[float] = [0.0, 0.0, 0.0],
    max_duration: float = DEFAULT_MAX_DURATION,
    dist_tol: float = DEFAULT_DIST_TOL,
    angle_tol: float = DEFAULT_ANGLE_TOL,
    dwell_time_required: float = DEFAULT_DWELL_TIME,
    output_dir: str = "data/evaluation/batch_run",
    output_images_dir: Optional[str] = None,
    save_session_plot: bool = True,
    cfg: Optional[Dict[str, Any]] = None,
    targets: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """
    Executes a single benchmark run under Gazebo with verified teleportation,
    odometry health watchdog, and unified dwell verification.

    The controller navigates with its own wheel odometry (/odom). The attained
    pose at every command pose is MEASURED with the Gazebo ground truth
    (`gz model -p`), which plays the role of the external measurement system
    required by ISO 18646-2; the odometry pose is recorded alongside it.
    """
    cfg = cfg or load_config()
    dt = float(cfg["kinematics"]["dt"])
    _, v_max_eff, w_max_eff = effective_speed_limits(cfg)
    win_n = int(cfg["docking_and_iso"]["window_samples"])
    settle_time = float(cfg["iso_protocol"]["waypoint_settle_time"])
    targets = [list(t) for t in (targets or [target])]

    print(f"\n>>> Starting (Gazebo ROS 2) : {run_name} (Initial pose: x={x0:.2f}m, y={y0:.2f}m, θ={math.degrees(th0):.1f}°)")

    if not robot.teleport_gazebo(x0, y0, th0):
        raise RuntimeError(
            f"Gazebo teleportation failed for {run_name} to (x={x0}, y={y0}, theta={th0}). "
            "Refusing to run trial with invalid/forged starting pose."
        )
    time.sleep(0.4)
    start_gt = robot.get_gazebo_ground_truth_pose()

    logger = DataLogger()
    start_time = time.time()
    success = True
    dwell_timer = 0.0
    measurements: List[Dict[str, Any]] = []

    for k, tgt in enumerate(targets):
        hold_time = dwell_time_required if k == len(targets) - 1 else settle_time
        pos_window: collections.deque[Tuple[float, float, float, float]] = collections.deque(maxlen=win_n)
        dwell_timer = 0.0
        leg_ok = False
        leg_start = time.time()
        if len(targets) > 1:
            print(f"    -> Command pose {k + 1}/{len(targets)}: {_target_label(tgt)}")

        last_loop_t = time.monotonic()

        while rclpy.ok():
            loop_now = time.monotonic()
            loop_step = loop_now - last_loop_t  # real (wall-clock) duration of the last cycle
            last_loop_t = loop_now
            elapsed = time.time() - start_time
            leg_elapsed = time.time() - leg_start
            if leg_elapsed > max_duration:
                print(f"    [Timeout] Mission ceiling of {max_duration:.1f}s reached.")
                break

            if not robot.is_odom_healthy():
                robot.stop()
                raise RuntimeError(f"Odometry stream frozen or invalid (NaN/stale) during Gazebo trial {run_name}.")

            pos = robot.get_position()
            if not all(math.isfinite(float(p)) for p in pos[:3]):
                robot.stop()
                raise RuntimeError(f"Non-finite odometry pose encountered during Gazebo trial {run_name}.")

            dx = tgt[0] - pos[0]
            dy = tgt[1] - pos[1]
            theta_r = recast_angle(pos[2])
            e_theta = recast_angle(pos[2] - tgt[2])

            dist_xy, _ = compute_se2_distance(dx, dy, e_theta)

            x_target_robot = dx * math.cos(theta_r) + dy * math.sin(theta_r)
            y_target_robot = -dx * math.sin(theta_r) + dy * math.cos(theta_r)

            in_0 = max(-1.0, min(1.0, x_target_robot / X_MAX))
            in_1 = max(-1.0, min(1.0, y_target_robot / Y_MAX))
            in_2 = max(-1.0, min(1.0, e_theta / math.pi))

            cost = in_0 ** 2 + in_1 ** 2 + in_2 ** 2

            cmd_raw = model([in_0, in_1, in_2])
            out_v = float(cmd_raw[0])
            out_w = float(cmd_raw[1])

            if not (math.isfinite(out_v) and math.isfinite(out_w)):
                v_cmd, w_cmd = 0.0, 0.0
            else:
                v_cmd = max(-v_max_eff, min(v_max_eff, out_v * v_max_eff))
                w_cmd = max(-w_max_eff, min(w_max_eff, out_w * w_max_eff))

            pos_window.append((elapsed, pos[0], pos[1], pos[2]))
            in_dock_envelope, is_stationary = check_docking_and_stationarity(
                dist_xy=dist_xy,
                e_theta=e_theta,
                v_cmd=v_cmd,
                w_cmd=w_cmd,
                pos_window=pos_window,
                dist_tol=dist_tol,
                angle_tol=angle_tol,
                cfg=cfg,
            )

            if leg_elapsed > 1.0 and in_dock_envelope and is_stationary:
                dwell_timer += loop_step
                if dwell_timer >= hold_time:
                    print(f"    [Success] Gazebo dock confirmed! Immobile for {dwell_timer:.1f}s at t={elapsed:.1f}s (d={dist_xy*100:.2f}cm, θ={math.degrees(abs(e_theta)):.1f}° by odometry)")
                    leg_ok = True
                    break
            else:
                dwell_timer = 0.0

            robot.set_cmd_vel(v_cmd, w_cmd)
            logger.log(position=pos, target=tgt, command=[v_cmd, w_cmd], grad=[0.0, 0.0], cost=cost)

            time.sleep(dt)

        robot.stop()
        time.sleep(0.1)
        odom_pose = robot.get_position()
        gt_pose = robot.get_gazebo_ground_truth_pose()
        if gt_pose is None:
            print("    [WARNING] Gazebo ground truth unavailable: attained pose recorded from ODOMETRY for this point.")
            meas_pose, source = odom_pose, "odometry_fallback"
        else:
            meas_pose, source = gt_pose, "gazebo_ground_truth"
        measurements.append({
            "point_index": k, "target": tgt, "reached": leg_ok, "source": source,
            "x": meas_pose[0], "y": meas_pose[1], "theta": meas_pose[2],
            "x_odom": odom_pose[0], "y_odom": odom_pose[1], "theta_odom": odom_pose[2],
        })
        if gt_pose is not None:
            drift = math.hypot(odom_pose[0] - gt_pose[0], odom_pose[1] - gt_pose[1])
            print(f"    [Measure] Ground truth: ({gt_pose[0]:+.3f}, {gt_pose[1]:+.3f}, {math.degrees(gt_pose[2]):+.1f}°) | "
                  f"odometry drift: {drift*100:.1f} cm")
        if not leg_ok:
            success = False
            break

    robot.stop()
    time.sleep(0.1)

    os.makedirs(output_dir, exist_ok=True)
    img_dir = output_images_dir if output_images_dir else output_dir
    os.makedirs(img_dir, exist_ok=True)

    slug = run_name.lower().replace(" ", "_").replace("-", "").replace("__", "_")
    csv_path = os.path.join(output_dir, f"{slug}.csv")
    png_path = os.path.join(img_dir, f"{slug}.png")
    logger.save(csv_path)
    if save_session_plot:
        logger.save_plot(png_path)

    final = measurements[-1]
    final_tgt = final["target"]
    err_dist = math.hypot(final["x"] - final_tgt[0], final["y"] - final_tgt[1])
    err_theta = abs(recast_angle(final["theta"] - final_tgt[2]))
    err_pose = math.hypot(err_dist, HALF_TRACK_B * err_theta)

    return {
        "name": run_name,
        "success": success,
        "elapsed": time.time() - start_time,
        "dwell_verified_sec": dwell_timer,
        "xf": final["x"],
        "yf": final["y"],
        "thf": final["theta"],
        "err_dist": err_dist,
        "err_theta": err_theta,
        "err_pose": err_pose,
        "start_measured": list(start_gt) if start_gt is not None else [float(x0), float(y0), float(th0)],
        "measurements": measurements,
    }


def run_batch_benchmark(
    weights_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    use_gazebo: bool = False,
    suite: Optional[str] = None,
    dist_tol: Optional[float] = None,
    angle_tol: Optional[float] = None,
    dwell_time: Optional[float] = None,
    max_duration: Optional[float] = None,
    repeats: Optional[int] = None,
    speed_scale: Optional[float] = None,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes the comprehensive benchmarking battery and synthesizes ISO 18646-2 metrology.
    Never silently falls back from Gazebo to kinematic simulation.
    """
    cfg = load_config(config_path)
    dock_cfg = cfg["docking_and_iso"]
    net_cfg = cfg["network_and_training"]

    weights_path = weights_path or net_cfg["weights_path"]
    suite = suite or dock_cfg["default_suite"]
    dist_tol = float(dist_tol if dist_tol is not None else dock_cfg["dist_tol"])
    angle_tol = float(angle_tol if angle_tol is not None else dock_cfg["angle_tol"])
    dwell_time = float(dwell_time if dwell_time is not None else dock_cfg["dwell_time"])
    max_duration = float(max_duration if max_duration is not None else dock_cfg["max_duration"])
    iso_cfg = cfg["iso_protocol"]
    repeats = max(1, int(repeats if repeats is not None else iso_cfg["repeats"]))
    speed_scale_eff, v_max_eff, w_max_eff = effective_speed_limits(cfg, speed_scale)
    cfg["kinematics"]["speed_scale"] = speed_scale_eff  # propagate the override to every run

    if suite == "iso":
        raw_scenarios = ISO_TEST_SCENARIOS
    elif suite == "extended":
        raw_scenarios = EXTENDED_TEST_SCENARIOS
    elif suite == "report":
        raw_scenarios = REPORT_TEST_SCENARIOS
    elif suite in ("full", "grid720"):
        raw_scenarios = build_full_720_scenarios()
    else:
        raw_scenarios = CANONICAL_TEST_SCENARIOS
    scenarios = [normalize_scenario(sc) for sc in raw_scenarios]
    n_points = sum(len(sc["targets"]) for sc in scenarios)

    jitter_xy = float(iso_cfg["initial_pose_jitter_xy_m"])
    jitter_th = float(iso_cfg["initial_pose_jitter_theta_rad"])
    measurement_source = "gazebo_ground_truth" if use_gazebo else "kinematic_state"

    now = datetime.now()
    timestamp_folder = now.strftime("test_%Y_%m_%d_%H_%M_%S")

    if output_dir and not os.path.isabs(output_dir):
        output_dir = os.path.join(_project_root, output_dir)  # relative to the project root, not the CWD
    base_name = os.path.basename(os.path.normpath(output_dir)) if output_dir else ""
    if output_dir and (base_name.startswith("test_") or base_name.startswith("relatorio")):
        test_dir = output_dir
    else:
        legacy_abs = os.path.join(_project_root, "data", "evaluation", "batch_run")
        base_eval_dir = output_dir if (output_dir and os.path.normpath(output_dir) != legacy_abs) else os.path.join(_project_root, "data", "evaluation")
        test_dir = os.path.join(base_eval_dir, timestamp_folder)

    data_dir = os.path.join(test_dir, "data")
    images_dir = os.path.join(test_dir, "images")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    print("\n" + "=" * 78)
    print("      LIMO OFFLINE LEARNING : BENCHMARK (ISO 18646-2 FORMULAS)")
    print("=" * 78)
    print(f"Policy Under Test    : {weights_path}")
    print(f"Execution Engine     : {'Gazebo (ROS 2)' if use_gazebo else 'Kinematic Simulation (20 Hz)'}")
    print(f"Attained-Pose Source : {measurement_source} (controller always navigates with its own odometry)")
    print(f"Kinematic Limits     : V_MAX = {v_max_eff:.3f} m/s (v_max {V_MAX:.2f} x speed_scale {speed_scale_eff:.2f}) | W_MAX = {w_max_eff:.2f} rad/s")
    print(f"Docking Envelope     : Position <= {dist_tol * 100:.1f} cm | Orientation <= {math.degrees(angle_tol):.1f}°")
    print(f"Stationary Dwell     : {dwell_time:.1f} s at the final command pose | {float(iso_cfg['waypoint_settle_time']):.1f} s at intermediate ones")
    print(f"Initial-Pose Jitter  : {jitter_xy * 100:.1f} cm / {math.degrees(jitter_th):.1f}° (ISO 18646-2: same initial pose -> 0)")
    print(f"Test Suite Selected  : {suite.upper()} ({len(scenarios)} scenarios, {n_points} measurement points x {repeats} reps)")
    print(f"Artifact Destination : {test_dir}")
    print("=" * 78)

    model = PioneerNN(
        input_size=int(net_cfg["input_size"]),
        hidden_size=int(net_cfg["hidden_size"]),
        output_size=int(net_cfg["output_size"]),
        use_bias=bool(net_cfg["use_bias"]),
    )
    model.load_from_json_file(weights_path)
    model.eval()

    results = []
    results_by_scenario: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)

    def _start_pose(idx: int, rep: int, sc: Dict[str, Any]) -> Tuple[float, float, float]:
        if rep == 1 or (jitter_xy == 0.0 and jitter_th == 0.0):
            return sc["x0"], sc["y0"], sc["th0"]
        rng = random.Random(42 + idx * 100 + rep)
        return (round(sc["x0"] + rng.gauss(0.0, jitter_xy), 4),
                round(sc["y0"] + rng.gauss(0.0, jitter_xy), 4),
                recast_angle(sc["th0"] + rng.gauss(0.0, jitter_th)))

    def _record(res: Dict[str, Any], idx: int, rep: int, sc: Dict[str, Any]) -> None:
        res["scenario_id"] = idx
        res["scenario_name"] = sc["name"]
        res["quadrant"] = sc["quadrant"]
        res["x0"] = sc["x0"]
        res["y0"] = sc["y0"]
        res["th0"] = sc["th0"]
        res["rep"] = rep
        results.append(res)
        results_by_scenario[idx].append(res)

    if use_gazebo:
        if not ROS2_AVAILABLE:
            raise RuntimeError(
                "Gazebo execution (--gazebo) was requested, but ROS 2 (rclpy) is not available. "
                "Refusing to silently fall back to kinematic simulation."
            )
        robot = None
        try:
            rclpy.init()
            robot = LimoROS2Interface(safety_limits=False)
            for idx, sc in enumerate(scenarios, start=1):
                for rep in range(1, repeats + 1):
                    rx0, ry0, rth0 = _start_pose(idx, rep, sc)
                    run_label = f"Run_{idx}_Q{sc['quadrant']}" if rep == 1 else f"Rep{rep}_Run_{idx}_Q{sc['quadrant']}"
                    res = run_gazebo_benchmark_run(
                        robot=robot,
                        model=model,
                        x0=rx0, y0=ry0, th0=rth0,
                        run_name=run_label,
                        targets=sc["targets"],
                        max_duration=max_duration,
                        dist_tol=dist_tol,
                        angle_tol=angle_tol,
                        dwell_time_required=dwell_time,
                        output_dir=data_dir,
                        output_images_dir=images_dir,
                        save_session_plot=(rep == 1 and len(scenarios) <= 20),
                        cfg=cfg,
                    )
                    _record(res, idx, rep, sc)
                    time.sleep(0.5)
        finally:
            if robot is not None:
                robot.stop()
                robot.cleanup()
            if ROS2_AVAILABLE and rclpy.ok():
                rclpy.shutdown()
    else:
        save_individual_plots = (len(scenarios) <= 20)
        for idx, sc in enumerate(scenarios, start=1):
            for rep in range(1, repeats + 1):
                rx0, ry0, rth0 = _start_pose(idx, rep, sc)
                run_label = f"Run_{idx}_Q{sc['quadrant']}" if rep == 1 else f"Rep{rep}_Run_{idx}_Q{sc['quadrant']}"
                res = run_simulated_benchmark_run(
                    model=model,
                    x0=rx0, y0=ry0, th0=rth0,
                    run_name=run_label,
                    targets=sc["targets"],
                    max_duration=max_duration,
                    dist_tol=dist_tol,
                    angle_tol=angle_tol,
                    dwell_time_required=dwell_time,
                    output_dir=data_dir,
                    output_images_dir=images_dir,
                    save_session_plot=(rep == 1 and save_individual_plots),
                    save_csv=True,
                    cfg=cfg,
                )
                _record(res, idx, rep, sc)

    if not results:
        print("[Error] No benchmark runs were executed.")
        return {}

    # ---- Measurement table: one row per (run, command pose) -------------------------
    # Same format as the manual real-robot sheet read by calculate_iso_metrics.py --manual.
    measurement_rows: List[Dict[str, Any]] = []
    for r in results:
        sc = scenarios[r["scenario_id"] - 1]
        for k, tgt in enumerate(sc["targets"]):
            m = next((mm for mm in r["measurements"] if mm["point_index"] == k), None)
            point = sc["name"] if len(sc["targets"]) == 1 else f"{sc['name']} - C{k + 1}"
            measurement_rows.append({
                "scenario_id": r["scenario_id"], "point": point, "rep": r["rep"],
                "xc": tgt[0], "yc": tgt[1], "oc_deg": round(math.degrees(tgt[2]), 3),
                "x": round(m["x"], 5) if m else "", "y": round(m["y"], 5) if m else "",
                "theta_deg": round(math.degrees(m["theta"]), 4) if m else "",
                "x_odom": round(m["x_odom"], 5) if m else "", "y_odom": round(m["y_odom"], 5) if m else "",
                "theta_odom_deg": round(math.degrees(m["theta_odom"]), 4) if m else "",
                "reached": bool(m and m["reached"]),
                "source": m["source"] if m else "not_reached",
                "start_x": round(r["start_measured"][0], 5), "start_y": round(r["start_measured"][1], 5),
                "start_theta_deg": round(math.degrees(r["start_measured"][2]), 4),
            })
    meas_csv_path = os.path.join(data_dir, "iso_measurements.csv")
    with open(meas_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(measurement_rows[0].keys()))
        writer.writeheader()
        writer.writerows(measurement_rows)

    # ---- ISO 18646-2 metrics PER MEASUREMENT POINT (same initial pose, n repeats) ------
    scenario_iso_rows = []
    print("\n" + "=" * 78)
    print("   ISO 18646-2 POSE CHARACTERISTICS PER COMMAND POSE (n repeated visits)")
    print("=" * 78)
    points_order: List[str] = []
    rows_by_point: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in measurement_rows:
        if row["point"] not in rows_by_point:
            points_order.append(row["point"])
        rows_by_point[row["point"]].append(row)

    for point in points_order:
        p_rows = rows_by_point[point]
        measured = [row for row in p_rows if row["x"] != ""]
        first = p_rows[0]
        sc = scenarios[first["scenario_id"] - 1]
        xc, yc, oc = float(first["xc"]), float(first["yc"]), math.radians(float(first["oc_deg"]))
        s_iso = compute_iso_18646_metrics(
            [{"xf": row["x"], "yf": row["y"], "thf": math.radians(row["theta_deg"])} for row in measured],
            xc=xc, yc=yc, oc=oc
        ) if measured else None
        s_succ = sum(1 for row in p_rows if row["reached"])
        s_rate = round(100.0 * s_succ / len(p_rows), 1)
        s_runs = [r for r in results_by_scenario[first["scenario_id"]]]
        mean_el = round(sum(r["elapsed"] for r in s_runs) / max(1, len(s_runs)), 2)
        if s_iso is None:
            print(f"  • {point:<44s} : no attained pose measured (Succ={s_rate:.0f}%)")
            continue
        drifts = [math.hypot(float(row["x_odom"]) - float(row["x"]), float(row["y_odom"]) - float(row["y"])) for row in measured]
        if len(points_order) <= 40 or not s_succ == len(p_rows):
            print(
                f"  • {point:<44s} (n={len(p_rows)}) : "
                f"Ap={s_iso['Ap']*100:.2f}cm | Rp={s_iso['Rp']*100:.2f}cm | "
                f"Ao={s_iso['Ao_abs_deg']:.2f}° | Ro={s_iso['Ro_deg']:.2f}° | Succ={s_rate:.0f}% | odom drift {sum(drifts)/len(drifts)*100:.1f}cm"
            )
        scenario_iso_rows.append({
            "scenario_id": first["scenario_id"],
            "scenario_name": sc["name"],
            "point": point,
            "quadrant": sc["quadrant"],
            "x0": sc["x0"],
            "y0": sc["y0"],
            "th0_deg": round(math.degrees(sc["th0"]), 1),
            "xc": xc, "yc": yc, "oc_deg": round(math.degrees(oc), 1),
            "reps": len(p_rows),
            "n_measured": s_iso["n"],
            "successes": s_succ,
            "success_rate_pct": s_rate,
            "Ap_m": round(s_iso["Ap"], 4),
            "Rp_m": round(s_iso["Rp"], 4),
            "Ao_deg": round(s_iso["Ao_abs_deg"], 2),
            "Ao_signed_deg": round(s_iso["Ao_deg"], 2),
            "Ro_deg": round(s_iso["Ro_deg"], 2),
            "Sl_m": round(s_iso["Sl"], 4),
            "So_deg": round(s_iso["So_deg"], 2),
            "mean_dist_err_m": round(s_iso["mean_err_pos"], 4),
            "mean_odom_drift_m": round(sum(drifts) / len(drifts), 4),
            "mean_elapsed_s": mean_el,
            "measurement_source": measurement_source,
        })

    if scenario_iso_rows:
        scen_csv_path = os.path.join(data_dir, "iso_metrics_by_scenario.csv")
        with open(scen_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(scenario_iso_rows[0].keys()))
            writer.writeheader()
            writer.writerows(scenario_iso_rows)
        calculus_dir = os.path.join(_project_root, "calculus")
        os.makedirs(calculus_dir, exist_ok=True)
        shutil.copy2(scen_csv_path, os.path.join(calculus_dir, "iso_metrics_by_scenario.csv"))

    # Pooled summary on DEVIATIONS from each command pose (indicative only).
    trials_for_iso = [
        {"xf": float(row["x"]) - float(row["xc"]), "yf": float(row["y"]) - float(row["yc"]),
         "thf": recast_angle(math.radians(float(row["theta_deg"]) - float(row["oc_deg"])))}
        for row in measurement_rows if row["x"] != ""
    ]
    iso_metrics = compute_iso_18646_metrics(trials_for_iso, xc=0.0, yc=0.0, oc=0.0)
    successful_runs = sum(1 for r in results if r["success"])
    success_rate_pct = round(100.0 * successful_runs / max(1, len(results)), 2)

    ap_limit = float(dock_cfg["iso_ap_limit_m"])
    ao_limit = float(dock_cfg["iso_ao_limit_deg"])

    # Verdict PER COMMAND POSE against the PROJECT limits (ISO 18646-2 itself defines no
    # pass/fail thresholds): each point's Ap / Ao within limits with 100% convergence.
    all_converged = successful_runs == len(results)
    worst_pose_ap = max((row["Ap_m"] for row in scenario_iso_rows), default=float("nan"))
    worst_pose_ao = max((row["Ao_deg"] for row in scenario_iso_rows), default=float("nan"))
    ap_ok = bool(scenario_iso_rows) and all_converged and all(row["Ap_m"] < ap_limit for row in scenario_iso_rows)
    ao_ok = bool(scenario_iso_rows) and all_converged and all(row["Ao_deg"] < ao_limit for row in scenario_iso_rows)

    print("\n" + "=" * 78)
    print("   SUMMARY — metrics computed with the ISO 18646-2 formulas")
    print("=" * 78)
    if iso_metrics:
        iso_metrics["success_rate"] = success_rate_pct
        iso_metrics["successful_runs"] = successful_runs
        iso_metrics["total_runs"] = len(results)
        print(f"  • Verdict per command pose (project limits) : Ap {'WITHIN LIMITS' if ap_ok else 'OUT OF LIMITS'} (worst {worst_pose_ap:.4f} m < {ap_limit:.2f} m) | "
              f"Ao {'WITHIN LIMITS' if ao_ok else 'OUT OF LIMITS'} (worst {worst_pose_ao:.2f}° < {ao_limit:.1f}°)")
        print(f"  • Convergence                     : {successful_runs}/{len(results)} runs = {success_rate_pct:.1f}%")
        print("  --- Pooled deviations over all command poses (indicative, not an ISO per-pose metric) ---")
        print(f"  • Sample Population (n)           : {iso_metrics['n']}")
        print(f"  • Position Accuracy (Ap)          : {iso_metrics['Ap']:.4f} m")
        print(f"  • Orientation Accuracy (Ao)       : {iso_metrics['Ao_abs_deg']:.2f}°")
        print(f"  • Position Repeatability (Rp)     : {iso_metrics['Rp']:.4f} m")
        print(f"  • Orientation Repeatability (Ro)  : {iso_metrics['Ro_deg']:.2f}°")

        iso_csv_path = os.path.join(data_dir, "iso_18646_metrics.csv")
        with open(iso_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Metric (ISO 18646-2 formulas)", "Value", "Unit", "Status vs project limits"])
            writer.writerow(["Worst Per-Pose Position Accuracy (Ap)", f"{worst_pose_ap:.4f}", "m", "WITHIN_PROJECT_LIMITS" if ap_ok else "OUT_OF_PROJECT_LIMITS"])
            writer.writerow(["Worst Per-Pose Orientation Accuracy (Ao)", f"{worst_pose_ao:.2f}", "deg", "WITHIN_PROJECT_LIMITS" if ao_ok else "OUT_OF_PROJECT_LIMITS"])
            writer.writerow(["Position Accuracy (Ap, pooled deviations, indicative)", f"{iso_metrics['Ap']:.4f}", "m", "INDICATIVE"])
            writer.writerow(["Orientation Accuracy (Ao, pooled deviations, indicative)", f"{iso_metrics['Ao_abs_deg']:.2f}", "deg", "INDICATIVE"])
            writer.writerow(["Position Repeatability (Rp, pooled deviations, indicative)", f"{iso_metrics['Rp']:.4f}", "m", "INDICATIVE"])
            writer.writerow(["Orientation Repeatability (Ro, pooled deviations, indicative)", f"{iso_metrics['Ro_deg']:.2f}", "deg", "INDICATIVE"])
            writer.writerow(["Convergence Success Rate", f"{success_rate_pct:.2f}", "%", "WITHIN_PROJECT_LIMITS" if all_converged else "OUT_OF_PROJECT_LIMITS"])
            writer.writerow(["Attained-pose measurement source", measurement_source, "", ""])
        print(f"\n[Success] Summary saved to: {iso_csv_path} | per-pose table: iso_metrics_by_scenario.csv | raw: iso_measurements.csv")

    params = {
        "test_id": timestamp_folder,
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weights_path": os.path.abspath(weights_path),
        "execution_mode": "Gazebo (ROS 2)" if use_gazebo else "Kinematic Simulation (20 Hz)",
        "suite": suite,
        "total_runs": len(results),
        "successful_runs": successful_runs,
        "success_rate_pct": success_rate_pct,
        "average_elapsed_sec": round(sum(r["elapsed"] for r in results) / max(1, len(results)), 2),
        "parameters": {
            "dist_tol_m": dist_tol,
            "angle_tol_rad": angle_tol,
            "dwell_time_s": dwell_time,
            "max_duration_s": max_duration,
            "half_track_b_m": HALF_TRACK_B,
            "speed_scale": speed_scale_eff,
            "v_max_nominal_mps": V_MAX,
            "v_max_effective_mps": v_max_eff,
            "w_max_radps": w_max_eff,
            "x_max_m": X_MAX,
            "y_max_m": Y_MAX,
            "repeats": repeats,
            "initial_pose_jitter_xy_m": jitter_xy,
            "initial_pose_jitter_theta_rad": jitter_th,
            "waypoint_settle_time_s": float(iso_cfg["waypoint_settle_time"]),
            "measurement_source": measurement_source,
        },
        "iso_18646_metrics": iso_metrics if iso_metrics else {},
        "iso_18646_verdict_per_pose": {
            "ap_compliant": ap_ok, "ao_compliant": ao_ok,
            "worst_pose_ap_m": worst_pose_ap, "worst_pose_ao_deg": worst_pose_ao,
            "note": ("Verdict per command pose (iso_metrics_by_scenario.csv) against PROJECT limits; "
                     "ISO 18646-2 defines the formulas, not pass/fail limits. iso_18646_metrics (pooled deviations) is indicative."),
        },
        "scenarios": [
            {"name": sc["name"], "x0": sc["x0"], "y0": sc["y0"], "th0": sc["th0"], "quadrant": sc["quadrant"], "targets": sc["targets"]}
            for sc in scenarios
        ],
        "runs_summary": [
            {
                "name": r["name"],
                "success": r["success"],
                "elapsed_sec": round(r["elapsed"], 3),
                "dwell_verified_sec": round(r.get("dwell_verified_sec", 0.0), 2),
                "final_pose": [round(r["xf"], 4), round(r["yf"], 4), round(r["thf"], 4)],
                "final_pose_source": measurement_source,
                "start_pose_measured": [round(v, 4) for v in r["start_measured"]],
                "err_dist_m": round(r["err_dist"], 4),
                "err_theta_deg": round(math.degrees(r["err_theta"]), 2),
                "err_pose_m": round(r.get("err_pose", 0.0), 4)
            }
            for r in results
        ],
        "artifacts": {
            "test_dir": os.path.abspath(test_dir),
            "params_json": os.path.abspath(os.path.join(test_dir, "params.json")),
            "data_dir": os.path.abspath(data_dir),
            "images_dir": os.path.abspath(images_dir),
            "iso_csv": os.path.abspath(os.path.join(data_dir, "iso_18646_metrics.csv")),
            "iso_measurements_csv": os.path.abspath(os.path.join(data_dir, "iso_measurements.csv")),
        }
    }
    params_path = os.path.join(test_dir, "params.json")
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    print(f"[Success] Batch benchmark parameters recorded in: {params_path}")

    if iso_metrics:
        try:
            from src.visualization.benchmark_visualizer import generate_all_evaluation_reports
            generate_all_evaluation_reports(
                batch_dir=data_dir,
                prefix="benchmark",
                regenerate_sessions=False,
                output_images_dir=images_dir
            )
        except Exception as e:
            print(f"[Visualizer] Plot generation notice: {e}")

        try:
            # Legacy mirror of the latest campaign. Previous contents are MOVED (never
            # deleted) to batch_run/_previous_<timestamp>/ so that suites never mix.
            legacy_dir = os.path.join(_project_root, "data", "evaluation", "batch_run")
            os.makedirs(legacy_dir, exist_ok=True)
            old_files = [fn for fn in os.listdir(legacy_dir) if os.path.isfile(os.path.join(legacy_dir, fn))]
            if old_files:
                archive = os.path.join(legacy_dir, f"_previous_{timestamp_folder}")
                os.makedirs(archive, exist_ok=True)
                for fn in old_files:
                    shutil.move(os.path.join(legacy_dir, fn), os.path.join(archive, fn))
            shutil.copy2(os.path.join(data_dir, "iso_18646_metrics.csv"), os.path.join(legacy_dir, "iso_18646_metrics.csv"))
            shutil.copy2(params_path, os.path.join(legacy_dir, "params.json"))
            for fn in os.listdir(data_dir):
                shutil.copy2(os.path.join(data_dir, fn), os.path.join(legacy_dir, fn))
            for fn in os.listdir(images_dir):
                shutil.copy2(os.path.join(images_dir, fn), os.path.join(legacy_dir, fn))
        except Exception as exc:
            print(f"[Warning] Could not refresh legacy mirror {legacy_dir}: {exc}")

    print("=" * 78 + "\n")
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated ISO 18646-2 Benchmarking Pipeline (AgileX LIMO).")
    parser.add_argument("--weights", "--model", dest="weights", type=str, default=None, help="Path to synaptic weights JSON")
    parser.add_argument("--outdir", type=str, default="data/evaluation", help="Destination directory for benchmark telemetry")
    parser.add_argument("--suite", type=str, default=None, choices=["iso", "extended", "canonical", "report", "full", "grid720"], help="Benchmark suite")
    parser.add_argument("--gazebo", action="store_true", help="Execute under live Gazebo simulation via ROS 2 (no silent fallback)")
    parser.add_argument("--sim", action="store_true", help="Force pure 20 Hz kinematic simulation")
    parser.add_argument("--dist-tol", type=float, default=None, help="Docking positioning tolerance (m)")
    parser.add_argument("--angle-tol", type=float, default=None, help="Docking orientation tolerance (rad)")
    parser.add_argument("--dwell-time", type=float, default=None, help="Required stationary dwell time at dock (s)")
    parser.add_argument("--max-time", type=float, default=None, help="Maximum duration ceiling (s)")
    parser.add_argument("--repeats", type=int, default=None, help="Number of repetitions per starting pose per ISO 18646-2")
    parser.add_argument("--speed-scale", type=float, default=None, help="Override kinematics.speed_scale from config.json (clamped to [0.2, 1.0])")
    args = parser.parse_args()

    if args.gazebo and args.sim:
        raise ValueError("Cannot specify both --gazebo and --sim simultaneously.")

    run_batch_benchmark(
        weights_path=args.weights,
        output_dir=args.outdir,
        use_gazebo=bool(args.gazebo),
        suite=args.suite,
        dist_tol=args.dist_tol,
        angle_tol=args.angle_tol,
        dwell_time=args.dwell_time,
        max_duration=args.max_time,
        repeats=args.repeats,
        speed_scale=args.speed_scale,
    )
