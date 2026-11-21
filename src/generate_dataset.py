"""
Canonical Offline Dataset Generator for Mobile Robot Docking
============================================================
Generates the 6-column supervisory training dataset (inputs, v, w, group_id) for offline 
behavioral cloning of the PioneerNN controller on the AgileX LIMO mobile robot.

Theoretical Framework:
----------------------
Complies strictly with the 9 canonical motion maneuvers established by the 
ENIB / CERV / Lab-STICC robotics laboratory (Prof. Patrick Hénaff):
    Class 1: Pure Forward Translation        (v > 0, w = 0)
    Class 2: Pure Reverse Translation        (v < 0, w = 0)
    Class 3: Pure Counter-Clockwise Pivot   (v = 0, w > 0)
    Class 4: Pure Clockwise Pivot           (v = 0, w < 0)
    Class 5: Forward Left Curve (Gentle)     (v > 0, w > 0)
    Class 6: Forward Right Curve (Gentle)    (v > 0, w < 0)
    Class 7: Reverse Left Curve (Parallel)   (v < 0, w < 0)
    Class 8: Reverse Right Curve (Parallel)  (v < 0, w > 0)
    Class 9: Terminal Docking Stop          (v = 0, w = 0)

Key Improvements:
-----------------
1. Restorative Deceleration Inside the Dock: The braking ramp does NOT vanish at
   the docking boundary (`d_stop_outer`). Inside the core (`d_align`) the expert
   keeps restorative proportional velocity down to an inner capture core
   (`d_stop_internal`, `d_stop_angle_internal`), so that closed-loop simulations
   of the expert converge to the dock.
2. Continuous Turning Law at +/-180 deg: Eliminates sign-flipping chattering
   around +/-pi and corrects the reverse-corridor heading feedback sign.
3. Full Spatial & Angular Coverage Behind the Robot: Populates pivot maneuvers
   when the target is behind the vehicle and misaligned, eliminating blind spots.
4. Centralized Configuration: Reads defaults from `config.json`.

Project: LIMO Offline Learning (CERV / Lab-STICC / ENIB)
Standards: ROS REP-103 & ISO 18646-2
"""

from __future__ import annotations

import os
import sys
import csv
import math
import random
import argparse
from typing import List, Dict, Tuple, Optional

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.config import load_config

_CFG = load_config()
_KIN = _CFG["kinematics"]
_EXP = _CFG["expert_and_dataset"]

# ==============================================================================
# KINEMATIC AND ARENA PARAMETERS (Loaded from config.json)
# ==============================================================================
V_MAX = float(_KIN["v_max"])
W_MAX = float(_KIN["w_max"])
X_MAX = float(_KIN["x_max"])
Y_MAX = float(_KIN["y_max"])
STEP_XY = float(_EXP["step_xy"])
NUM_ANGLES = int(_EXP["num_angles"])

STEER_DEADBAND = float(_EXP["steer_deadband"])
REVERSE_DEADBAND = float(_EXP["reverse_deadband"])
D_STOP = float(_EXP["d_stop_outer"])
D_STOP_INTERNAL = float(_EXP["d_stop_internal"])
D_STOP_ANGLE_TOL = float(_EXP["d_stop_angle_internal"])
MAX_PIVOT_PHI = float(_EXP["max_pivot_phi"])
D_BRAKE = float(_EXP["d_brake"])

# Expert supervisor gains and thresholds (config.json -> expert_and_dataset)
D_ALIGN = float(_EXP["d_align"])                      # radius of the terminal centering/alignment core (m)
K_V_DOCK = float(_EXP["k_v_dock"])                    # proportional linear gain inside the core (1/s)
K_W = float(_EXP["k_w"])                              # proportional angular gain everywhere (1/s)
V_DOCK_DEADBAND = float(_EXP["v_dock_deadband"])      # |v| below this is zeroed inside the stop core (m/s)
X_STOP_TOL = float(_EXP["x_stop_tol"])                # longitudinal tolerance of the stop core (m)
RAMP_MIN = float(_EXP["ramp_min"])                    # minimum fraction of v_max on the braking ramp
CORRIDOR_X = float(_EXP["corridor_x"])                # reverse corridor: target at least this far behind (m)
CORRIDOR_Y = float(_EXP["corridor_y"])                # reverse corridor: max lateral offset (m)
CORRIDOR_THETA = float(_EXP["corridor_theta"])        # reverse corridor: max heading error (rad)
CORRIDOR_PHI = float(_EXP["corridor_phi"])            # reverse corridor: max rear bearing (rad)
CORRIDOR_THETA_GAIN = float(_EXP["corridor_theta_gain"])  # heading term in the reverse steering error
NEAR_FIELD = float(_EXP["near_field"])                # forward approach: near-field radius (m)
STEER_THETA_NEAR = float(_EXP["steer_theta_near"])    # heading term in the near-field steering error
STEER_THETA_FAR = float(_EXP["steer_theta_far"])      # strategic-heading term in the far-field steering error
SYM_BREAK_THETA = float(_EXP["sym_break_theta"])      # |e_theta| above this -> consistent CCW alignment (rad)
SYM_BREAK_PHI = float(_EXP["sym_break_phi"])          # |phi| above this -> consistent CCW pivot (rad)
CLASS_V_EPS = float(_EXP["class_v_eps"])              # |v| <= this counts as "no translation" (m/s)
CLASS_W_EPS = float(_EXP["class_w_eps"])              # |w| <= this counts as "no rotation" (rad/s)

SAMPLES_PER_CLASS = int(_EXP["samples_per_class"])
COLUMNS = ["x_target_robot", "y_target_robot", "theta_robot", "v_robot", "w_robot", "group_id"]

ENIB_MANEUVER_NAMES = {
    1: "Class 1: Pure Forward Translation (v > 0, w = 0)",
    2: "Class 2: Pure Reverse Translation (v < 0, w = 0)",
    3: "Class 3: Pure Counter-Clockwise Pivot (v = 0, w > 0)",
    4: "Class 4: Pure Clockwise Pivot (v = 0, w < 0)",
    5: "Class 5: Forward Left Curve (v > 0, w > 0)",
    6: "Class 6: Forward Right Curve (v > 0, w < 0)",
    7: "Class 7: Reverse Left Curve (v < 0, w < 0)",
    8: "Class 8: Reverse Right Curve (v < 0, w > 0)",
    9: "Class 9: Terminal Docking Stop (v = 0, w = 0)",
}


JITTERED_COUNTS: Dict[int, int] = {}


def recast_angle(angle_rad: float) -> float:
    """
    Wraps an angle into the canonical interval (-pi, +pi].
    """
    return math.atan2(math.sin(float(angle_rad)), math.cos(float(angle_rad)))


def compute_theta_strategic(x: float, y: float) -> float:
    """
    Computes the canonical ENIB strategic docking orientation.
    """
    return math.tanh(10.0 * float(x)) * math.atan(1.0 * float(y))


def classify_enib_maneuver(v: float, w: float) -> Tuple[int, str]:
    """
    Classifies action pair (v, w) into the 9 canonical ENIB maneuvers.
    """
    V_EPS = CLASS_V_EPS
    W_EPS = CLASS_W_EPS

    if abs(v) <= V_EPS and abs(w) <= W_EPS:
        m_id = 9
    elif abs(v) <= V_EPS:
        m_id = 3 if w > 0.0 else 4
    elif v > V_EPS:
        if abs(w) <= W_EPS:
            m_id = 1
        elif w > 0.0:
            m_id = 5
        else:
            m_id = 6
    else:
        if abs(w) <= W_EPS:
            m_id = 2
        elif w < 0.0:
            m_id = 7
        else:
            m_id = 8

    return m_id, ENIB_MANEUVER_NAMES[m_id]


def expert_rule_based_controller(
    x_tr: float,
    y_tr: float,
    theta_r: float,
    v_max: float = V_MAX,
    w_max: float = W_MAX,
    d_stop: float = D_STOP_INTERNAL,
    d_stop_angle_tol: float = D_STOP_ANGLE_TOL,
    d_brake: float = D_BRAKE,
) -> Tuple[float, float, int]:
    """
    Deterministic, Lyapunov-consistent expert supervisor with restorative feedback
    inside the docking core (radius `d_align`) down to the inner stop core
    (`d_stop_internal`) and continuous turning across +/-pi without chattering.
    """
    dist = math.hypot(x_tr, y_tr)
    e_theta = recast_angle(theta_r)
    phi = math.atan2(y_tr, x_tr)

    # 1. Terminal Docking Core (dist <= d_align): restorative centering + heading alignment
    if dist <= D_ALIGN:
        if dist <= d_stop and abs(x_tr) <= X_STOP_TOL:
            v = 0.0
        else:
            v = max(-v_max, min(v_max, K_V_DOCK * x_tr))
            if abs(v) < V_DOCK_DEADBAND and dist <= d_stop:
                v = 0.0

        if abs(e_theta) <= d_stop_angle_tol and dist <= d_stop:
            w = 0.0
        else:
            # Smooth CCW symmetry breaking near +/-pi to prevent chattering
            eth_eff = -math.pi if e_theta > SYM_BREAK_THETA else e_theta
            w = max(-w_max, min(w_max, -K_W * eth_eff))
            if abs(e_theta) <= d_stop_angle_tol:
                w = 0.0

        m_id, _ = classify_enib_maneuver(v, w)
        return v, w, m_id

    # 2. Reverse Parking Corridor: only when target is behind AND heading is already near 0
    if x_tr < CORRIDOR_X and abs(y_tr) <= CORRIDOR_Y and abs(e_theta) < CORRIDOR_THETA:
        phi_rear = math.atan2(y_tr, -x_tr)
        if abs(phi_rear) <= CORRIDOR_PHI:
            ramp = min(1.0, max(RAMP_MIN, dist / d_brake))
            v = -v_max * ramp
            # Corrected negative feedback sign on both phi_rear and e_theta
            steer_err_rear = phi_rear + CORRIDOR_THETA_GAIN * e_theta
            if abs(steer_err_rear) <= REVERSE_DEADBAND:
                w = 0.0
            else:
                w = max(-w_max, min(w_max, -K_W * steer_err_rear))
            m_id, _ = classify_enib_maneuver(v, w)
            return v, w, m_id

    # 3. In-Place Pivot Zone: target behind (misaligned for reverse) or on flanks
    if x_tr < 0.0 or abs(phi) > MAX_PIVOT_PHI:
        v = 0.0
        # Consistent CCW turn when target is directly behind (phi near +/-pi)
        phi_eff = math.pi if (phi > SYM_BREAK_PHI or phi < -SYM_BREAK_PHI) else phi
        w = max(-w_max, min(w_max, K_W * phi_eff))
        m_id, _ = classify_enib_maneuver(v, w)
        return v, w, m_id

    # 4. Forward Approach (x_tr >= 0 and |phi| <= MAX_PIVOT_PHI)
    ramp = min(1.0, max(RAMP_MIN, dist / d_brake))
    v = v_max * ramp

    if dist < NEAR_FIELD:
        steer_err = phi - STEER_THETA_NEAR * e_theta
    else:
        th_s = compute_theta_strategic(x_tr, y_tr)
        steer_err = phi - STEER_THETA_FAR * th_s

    if abs(steer_err) <= STEER_DEADBAND:
        w = 0.0
    else:
        w = max(-w_max, min(w_max, K_W * steer_err))

    m_id, _ = classify_enib_maneuver(v, w)
    return v, w, m_id


def generate_balanced_dataset(
    x_max: float = X_MAX,
    y_max: float = Y_MAX,
    step_xy: float = STEP_XY,
    num_angles: int = NUM_ANGLES,
    samples_per_class: int = SAMPLES_PER_CLASS,
) -> Tuple[List[List[float]], Dict[int, int]]:
    """
    Constructs the canonical offline dataset across the spatial arena with
    stratified distance-ring sampling (terminal core, braking ring, and far field
    including behind the robot) and bilateral sagittal symmetry.
    """
    # Separate pools by (class_id, distance_band) to prevent dense sub-grids from starving far-field regions
    # band 0: dist <= 0.08m (docking envelope)
    # band 1: 0.08m < dist <= 0.80m (braking & transition ring, including behind robot)
    # band 2: dist > 0.80m (far field across all 4 quadrants)
    banded_pools: Dict[int, Dict[int, Dict[Tuple[float, float, float], List[float]]]] = {
        m_id: {0: {}, 1: {}, 2: {}} for m_id in range(1, 10)
    }

    def _add_sample(x: float, y: float, th: float) -> None:
        th_w = recast_angle(th)
        v, w, m_id = expert_rule_based_controller(x, y, th_w)
        dist = math.hypot(x, y)
        band = 0 if dist <= D_STOP else (1 if dist <= 0.80 else 2)  # 0.80 m: sampling band limit
        key = (round(x, 4), round(y, 4), round(th_w, 4))
        if key not in banded_pools[m_id][band]:
            banded_pools[m_id][band][key] = [key[0], key[1], key[2], round(v, 4), round(w, 4)]

        # Sagittal mirror: (x, -y, -theta, v, -w)
        if abs(abs(th_w) - math.pi) > 1e-3:
            my = -y
            mth = recast_angle(-th_w)
            mv, mw, mm_id = expert_rule_based_controller(x, my, mth)
            mkey = (round(x, 4), round(my, 4), round(mth, 4))
            if mkey not in banded_pools[mm_id][band]:
                banded_pools[mm_id][band][mkey] = [mkey[0], mkey[1], mkey[2], round(mv, 4), round(mw, 4)]

    # 1. Primary 5m x 5m arena grid (step 0.20m, 24 angles)
    n_steps_x = int(round(2.0 * x_max / step_xy))
    n_steps_y = int(round(2.0 * y_max / step_xy))
    xs = [round(-x_max + i * step_xy, 2) for i in range(n_steps_x + 1)]
    ys = [round(-y_max + i * step_xy, 2) for i in range(n_steps_y + 1)]
    thetas = [round(-math.pi + (i + 0.5) * (2.0 * math.pi / num_angles), 4) for i in range(num_angles)]
    for x in xs:
        for y in ys:
            for th in thetas:
                _add_sample(x, y, th)

    # 2. Terminal docking sub-grid (|x|, |y| <= 0.08m, step 4.0mm, 48 angles + inner aligned core)
    dock_step = 0.0040
    n_dock = int(round(0.16 / dock_step))
    dock_xs = [round(-0.08 + i * dock_step, 4) for i in range(n_dock + 1)]
    dock_ys = [round(-0.08 + i * dock_step, 4) for i in range(n_dock + 1)]
    dock_thetas = [round(-math.pi + i * (2.0 * math.pi / 48), 4) for i in range(48)] + [
        round(-0.020 + i * 0.004, 4) for i in range(11)
    ]
    for x in dock_xs:
        for y in dock_ys:
            for th in dock_thetas:
                _add_sample(x, y, th)

    # 2b. Ultra-fine inner stop core (|x|, |y| <= D_STOP_INTERNAL, |th| <= D_STOP_ANGLE_TOL)
    core_xs = [round(-D_STOP_INTERNAL + i * (2.0 * D_STOP_INTERNAL / 16), 4) for i in range(17)]
    core_ys = [round(-D_STOP_INTERNAL + i * (2.0 * D_STOP_INTERNAL / 16), 4) for i in range(17)]
    core_ths = [round(-D_STOP_ANGLE_TOL + i * (2.0 * D_STOP_ANGLE_TOL / 20), 4) for i in range(21)]
    for x in core_xs:
        for y in core_ys:
            for th in core_ths:
                _add_sample(x, y, th)

    # 3. Full 360-degree near/mid-field ring (|x|, |y| <= 0.80m, step 0.04m, 32 angles)
    # Covers front, flanks, AND directly behind the robot without spatial gaps!
    ring_xs = [round(-0.80 + i * 0.04, 3) for i in range(41)]
    ring_ys = [round(-0.80 + i * 0.04, 3) for i in range(41)]
    ring_thetas = [round(-math.pi + (i + 0.5) * (2.0 * math.pi / 32), 4) for i in range(32)]
    for x in ring_xs:
        for y in ring_ys:
            for th in ring_thetas:
                _add_sample(x, y, th)

    # 4. Forward & Reverse corridors (-2.5m <= x <= 2.5m, |y| <= 0.50m, step 0.05m, 32 angles)
    corr_xs = [round(-2.50 + i * 0.05, 3) for i in range(101)]
    corr_ys = [round(-0.50 + i * 0.05, 3) for i in range(21)]
    for x in corr_xs:
        for y in corr_ys:
            for th in ring_thetas:
                _add_sample(x, y, th)

    # 5. Stratified Balancing Across Distance Bands (5,000 unique per class)
    balanced_samples: List[List[float]] = []
    final_counts: Dict[int, int] = {}

    for m_id in range(1, 10):
        rng = random.Random(42 + m_id)
        band_lists = [[row + [tuple(row[:3])] for row in banded_pools[m_id][b].values()] for b in (0, 1, 2)]
        non_empty_bands = [b_list for b_list in band_lists if len(b_list) > 0]

        selected: List[List[float]] = []
        if non_empty_bands:
            per_band_quota = samples_per_class // len(non_empty_bands)
            leftover_pool: List[List[float]] = []
            for b_list in non_empty_bands:
                rng.shuffle(b_list)
                take = min(len(b_list), per_band_quota)
                selected.extend(b_list[:take])
                leftover_pool.extend(b_list[take:])

            if len(selected) < samples_per_class and leftover_pool:
                rng.shuffle(leftover_pool)
                need = samples_per_class - len(selected)
                selected.extend(leftover_pool[:need])

            all_unique = [item for b_list in non_empty_bands for item in b_list]
            while len(selected) < samples_per_class:
                base = rng.choice(all_unique)
                jx = round(base[0] + rng.gauss(0.0, 0.0005), 4)
                jy = round(base[1] + rng.gauss(0.0, 0.0005), 4)
                jth = round(recast_angle(base[2] + rng.gauss(0.0, 0.0005)), 4)
                selected.append([jx, jy, jth, base[3], base[4], base[5]])  # jittered copy inherits the base group

        n_unique_total = sum(len(b) for b in non_empty_bands) if non_empty_bands else 0
        n_jitter = max(0, min(len(selected), samples_per_class) - n_unique_total)
        JITTERED_COUNTS[m_id] = n_jitter
        balanced_samples.extend(selected[:samples_per_class])
        final_counts[m_id] = len(selected[:samples_per_class])

    random.Random(42).shuffle(balanced_samples)
    # group_id: one id per unique state; jittered copies share the id of their base
    # state so that train/validation splits can keep a whole group on one side.
    _gid: Dict[Tuple[float, float, float], int] = {}
    for row in balanced_samples:
        row[5] = _gid.setdefault(row[5], len(_gid))
    return balanced_samples, final_counts


def build_dataset(
    output_path: Optional[str] = None,
    samples_per_class: Optional[int] = None,
) -> int:
    """
    Executes dataset construction and exports the 6-column CSV. All expert gains
    and grid parameters come from config.json (or LIMO_CONFIG_PATH), read at import.
    """
    cfg = load_config()
    exp_cfg = cfg["expert_and_dataset"]
    out_csv = output_path or exp_cfg["dataset_csv"]
    spc = int(samples_per_class if samples_per_class is not None else exp_cfg["samples_per_class"])

    total_samples = spc * 9
    resolved_path = out_csv if os.path.isabs(out_csv) else os.path.join(_project_root, out_csv)
    os.makedirs(os.path.dirname(resolved_path), exist_ok=True)

    print("\n" + "=" * 78)
    print("   LIMO CANONICAL OFFLINE DATASET GENERATOR (ENIB BENCHMARK SCHEMA)")
    print("=" * 78)
    print(f"Arena Boundary        : [-{X_MAX:.1f}, +{X_MAX:.1f}] x [-{Y_MAX:.1f}, +{Y_MAX:.1f}] m")
    print(f"Inner Stop Core       : {D_STOP_INTERNAL*100:.2f} cm (Restorative control inside 8.0 cm dock)")
    print(f"Inner Heading Tol     : {math.degrees(D_STOP_ANGLE_TOL):.2f}°")
    print(f"Maneuver Schema       : 9 Canonical ENIB Classes ({spc:,} per class)")
    print(f"Total Target Dataset  : {total_samples:,} samples (Strictly 11.11% per maneuver)")
    print(f"Destination CSV File  : {resolved_path}")
    print("=" * 78 + "\n")

    samples, class_counts = generate_balanced_dataset(samples_per_class=spc)

    with open(resolved_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(samples)

    print("\n" + "-" * 78)
    print("  STRATIFIED DISTRIBUTION ACROSS THE 9 ENIB CANONICAL MANEUVERS")
    print("-" * 78)
    for m_id in range(1, 10):
        cnt = class_counts[m_id]
        pct = (cnt / float(len(samples))) * 100.0
        print(f"  {ENIB_MANEUVER_NAMES[m_id]:<58} : {cnt:6d} ({pct:5.2f}%) | jittered copies: {JITTERED_COUNTS.get(m_id, 0)}")
    print("-" * 78)
    print(f"Successfully generated {len(samples):,} samples in: {resolved_path}\n")

    return len(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the balanced LIMO offline dataset (config.json -> data/dataset.csv).")
    parser.add_argument("--output", type=str, default=None, help="Destination CSV file path")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Quota per maneuver class")
    args = parser.parse_args()

    build_dataset(output_path=args.output, samples_per_class=args.samples_per_class)
