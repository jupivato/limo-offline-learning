"""
Campaign Overview (trajectory summary + HTML dashboard)
=======================================================
Quick overview of one benchmark campaign (data/evaluation/test_*/):
- `<prefix>_trajectory.png`: all trajectories with start / end headings;
- `<prefix>_dashboard.html`: self-contained web page (trajectories, pooled indicators,
  per-trial table) for demonstrations.

The figures and tables of the final report are produced by `report_figures.py`.
Indicators shown here are POOLED over all starting poses (indicative only); the
ISO 18646-2 results per starting pose are in data/iso_metrics_by_scenario.csv.

Project: LIMO Offline Learning (CERV / ENIB)
"""

import os
import sys
import re
import glob
import csv
import math
import json
from typing import List, Dict, Any, Optional, Tuple

# Dynamic project root resolution
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.config import load_config, evaluate_csv_trial_convergence

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.gridspec import GridSpec
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# Canonical tab10 / tab20 color palettes
TAB10_HEX = [
    "#1f77b4",  # Blue
    "#ff7f0e",  # Orange
    "#2ca02c",  # Green
    "#d62728",  # Red
    "#9467bd",  # Purple
    "#8c564b",  # Brown
    "#e377c2",  # Pink
    "#7f7f7f",  # Gray
    "#bcbd22",  # Olive
    "#17becf",  # Cyan
]

TAB20_HEX = [
    "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
    "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
    "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
    "#17becf", "#9edae5"
]



def recast_angle(angle_rad: float) -> float:
    """Wraps an angle into the canonical interval (-pi, pi]."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def natural_sort_key(s: str):
    """Natural sort key to order run_1, run_2, ..., run_10, run_20 correctly."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def load_benchmark_trials(batch_dir: str) -> List[Dict[str, Any]]:
    """Loads all evaluation CSV telemetry traces from a directory with natural sorting."""
    csvs = glob.glob(os.path.join(batch_dir, "run_*.csv"))
    if not csvs:
        csvs = glob.glob(os.path.join(batch_dir, "*session_*.csv"))
    if not csvs:
        csvs = glob.glob(os.path.join(batch_dir, "*.csv"))
        csvs = [c for c in csvs if "iso" not in os.path.basename(c).lower()]

    if not csvs and os.path.isdir(os.path.join(batch_dir, "data")):
        batch_dir = os.path.join(batch_dir, "data")
        csvs = glob.glob(os.path.join(batch_dir, "run_*.csv"))
        if not csvs:
            csvs = glob.glob(os.path.join(batch_dir, "*session_*.csv"))
        if not csvs:
            csvs = glob.glob(os.path.join(batch_dir, "*.csv"))
            csvs = [c for c in csvs if "iso" not in os.path.basename(c).lower()]

    csvs = sorted(csvs, key=natural_sort_key)
    trials = []

    # Check if params.json exists in directory to retrieve ground-truth test status and scenario names
    run_success_lookup = {}
    scenario_name_lookup = {}
    for p_candidate in [os.path.join(batch_dir, "params.json"), os.path.join(os.path.dirname(batch_dir), "params.json")]:
        if os.path.exists(p_candidate):
            try:
                with open(p_candidate, "r", encoding="utf-8") as pf:
                    pj = json.load(pf)
                    for r_item in pj.get("runs_summary", []):
                        r_name = r_item.get("name", "").lower().replace("-", "_").replace("__", "_")
                        run_success_lookup[r_name] = bool(r_item.get("success", False))
                    for idx_s, s_item in enumerate(pj.get("scenarios", []), start=1):
                        scenario_name_lookup[idx_s] = s_item.get("name", f"Session {idx_s}")
            except Exception:
                pass

    for idx, path in enumerate(csvs, start=1):
        with open(path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        if not reader:
            continue

        name = os.path.splitext(os.path.basename(path))[0]
        t = [float(r["timestamp"]) for r in reader]
        x = [float(r["x"]) for r in reader]
        y = [float(r["y"]) for r in reader]
        th = [float(r["theta"]) for r in reader]
        vl = [float(r["v_lin"]) for r in reader]
        va = [float(r["v_ang"]) for r in reader]

        # Load any additional repetitions (rep2_*, rep3_*, ...) for this run
        rep_traces = []
        rep_pattern = os.path.join(batch_dir, f"rep*_{name}.csv")
        for rep_path in sorted(glob.glob(rep_pattern), key=natural_sort_key):
            try:
                with open(rep_path, "r", encoding="utf-8") as rf:
                    rep_rows = list(csv.DictReader(rf))
                if rep_rows:
                    rep_name = os.path.splitext(os.path.basename(rep_path))[0]
                    rep_slug = rep_name.lower().replace("-", "_").replace("__", "_")
                    if rep_slug in run_success_lookup:
                        rep_succ = run_success_lookup[rep_slug]
                    else:
                        rep_succ = evaluate_csv_trial_convergence(rep_rows)
                    rep_traces.append({
                        "name": rep_name,
                        "x": [float(r["x"]) for r in rep_rows],
                        "y": [float(r["y"]) for r in rep_rows],
                        "th": [float(r["theta"]) for r in rep_rows],
                        "x0": float(rep_rows[0]["x"]),
                        "y0": float(rep_rows[0]["y"]),
                        "th0": float(rep_rows[0]["theta"]),
                        "xf": float(rep_rows[-1]["x"]),
                        "yf": float(rep_rows[-1]["y"]),
                        "thf": float(rep_rows[-1]["theta"]),
                        "success": rep_succ,
                    })
            except Exception:
                pass

        # Tracking errors
        ex = [float(r.get("e_x", x[i])) for i, r in enumerate(reader)]
        ey = [float(r.get("e_y", y[i])) for i, r in enumerate(reader)]
        eth = [float(r.get("e_theta", recast_angle(th[i]))) for i, r in enumerate(reader)]

        x0, y0, th0 = x[0], y[0], th[0]
        xf, yf, thf = x[-1], y[-1], th[-1]

        # Determine arena quadrant
        if x0 >= 0 and y0 >= 0:
            quad = 1
        elif x0 < 0 and y0 >= 0:
            quad = 2
        elif x0 < 0 and y0 < 0:
            quad = 3
        else:
            quad = 4

        dists = [math.hypot(px, py) for px, py in zip(x, y)]
        min_d = min(dists)
        min_idx = dists.index(min_d)
        min_t = t[min_idx] - t[0]
        final_d = math.hypot(xf, yf)
        final_eth = abs(recast_angle(thf))
        duration = t[-1] - t[0]

        avg_v = sum(vl) / len(vl)
        mode = "Reverse Docking" if avg_v < -0.01 else "Forward"
        canonical_slug = name.lower().replace("-", "_").replace("__", "_")
        if canonical_slug in run_success_lookup:
            success = run_success_lookup[canonical_slug]
        else:
            success = evaluate_csv_trial_convergence(reader)

        trials.append({
            "index": idx,
            "name": name,
            "scenario_name": scenario_name_lookup.get(_scenario_id_from_name(name, idx), f"Session {idx}"),
            "session_label": f"Session {idx}",
            "path": path,
            "quadrant": quad,
            "mode": mode,
            "t": t, "x": x, "y": y, "th": th, "vl": vl, "va": va,
            "ex": ex, "ey": ey, "eth": eth,
            "x0": x0, "y0": y0, "th0": th0,
            "xf": xf, "yf": yf, "thf": thf,
            "dist_start": math.hypot(x0, y0),
            "final_d": final_d,
            "final_eth_deg": math.degrees(final_eth),
            "min_d": min_d,
            "min_t": min_t,
            "duration": duration,
            "success": success,
            "n_samples": len(reader),
            "reps": rep_traces
        })

    return trials


def _scenario_id_from_name(name: str, fallback: int) -> int:
    """Scenario number taken from the file name (run_<N>_q<M>); falls back to the list position."""
    m = re.search(r"run_(\d+)_q\d+", name.lower())
    return int(m.group(1)) if m else fallback


def compute_iso_from_trials(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculates ISO 18646-2 metrological performance indicators across all trials and repetitions."""
    all_samples = []
    for t in trials:
        all_samples.append({"xf": t["xf"], "yf": t["yf"], "thf": t["thf"], "success": bool(t.get("success", False))})
        for rep in t.get("reps", []):
            all_samples.append({
                "xf": rep["xf"],
                "yf": rep["yf"],
                "thf": rep["thf"],
                "success": bool(rep.get("success", t.get("success", False))),
            })

    n = len(all_samples)
    if n == 0:
        return {}

    xs = [s["xf"] for s in all_samples]
    ys = [s["yf"] for s in all_samples]
    ths = [s["thf"] for s in all_samples]
    n_succ = sum(1 for s in all_samples if s["success"])

    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    Ap = math.hypot(x_bar, y_bar)

    zs = [recast_angle(th) for th in ths]
    z_bar = sum(zs) / n
    Ao_deg = math.degrees(abs(z_bar))

    ls = [math.hypot(x_bar - x, y_bar - y) for x, y in zip(xs, ys)]
    l_bar = sum(ls) / n

    if n > 1:
        Sl = math.sqrt(sum((l - l_bar) ** 2 for l in ls) / (n - 1))
        So_rad = math.sqrt(sum((z - z_bar) ** 2 for z in zs) / (n - 1))
    else:
        Sl = 0.0
        So_rad = 0.0

    So_deg = math.degrees(So_rad)
    Rp = l_bar + 3.0 * Sl
    Ro_deg = 3.0 * So_deg

    return {
        "n": n,
        "n_success": n_succ,
        "n_sessions": len(trials),
        "n_sessions_success": sum(1 for t in trials if t.get("success", False)),
        "x_bar": x_bar, "y_bar": y_bar,
        "Ap": Ap, "Ao_deg": Ao_deg,
        "Rp": Rp, "Ro_deg": Ro_deg,
        "Sl": Sl, "So_deg": So_deg,
        "success_rate": (n_succ / n) * 100.0,
    }


def compute_iso_from_measurements(measurements_csv: str) -> Dict[str, Any]:
    """
    Pooled (indicative) indicators computed on the DEVIATIONS of each measured attained
    pose from its own command pose, read from `iso_measurements.csv` (written by the
    benchmark). Returns {} if the file does not exist.
    """
    if not os.path.exists(measurements_csv):
        return {}
    from calculus.calculate_iso_metrics import compute_iso_18646_metrics
    with open(measurements_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    samples = []
    n_reached = 0
    for r in rows:
        if r.get("x", "") == "":
            continue
        reached = str(r.get("reached", "True")).lower() == "true"
        n_reached += int(reached)
        samples.append({
            "xf": float(r["x"]) - float(r["xc"]),
            "yf": float(r["y"]) - float(r["yc"]),
            "thf": recast_angle(math.radians(float(r["theta_deg"]) - float(r["oc_deg"]))),
        })
    m = compute_iso_18646_metrics(samples, 0.0, 0.0, 0.0) if samples else None
    if not m:
        return {}
    return {
        "n": len(rows), "n_success": n_reached,
        "x_bar": m["x_bar"], "y_bar": m["y_bar"],
        "Ap": m["Ap"], "Ao_deg": m["Ao_abs_deg"], "Rp": m["Rp"], "Ro_deg": m["Ro_deg"],
        "Sl": m["Sl"], "So_deg": m["So_deg"],
        "success_rate": (n_reached / len(rows)) * 100.0 if rows else 0.0,
        "measurement_source": rows[0].get("source", ""),
    }


def _format_deg_360(rad: float) -> str:
    """Formats angle in [0, 360) degrees for unambiguous report headings."""
    d = (math.degrees(rad) + 360.0) % 360.0
    if abs(d - 360.0) < 0.05 or abs(d) < 0.05:
        d = 0.0
    return f"{d:.0f}°"


def _fmt_coord(val: float) -> str:
    v = 0.0 if abs(val) < 0.05 else val
    return f"{v:.0f}"


def _draw_heading_arrow(ax, x_pt: float, y_pt: float, theta_rad: float, arr_len: float, color: str, lw: float = 2.6, scale: int = 18, zorder: int = 8, ls: str = "-"):
    """Draws a crisp directional heading arrow with a white halo outline and returns the tip (x_tip, y_tip)."""
    x_tip = x_pt + arr_len * math.cos(theta_rad)
    y_tip = y_pt + arr_len * math.sin(theta_rad)
    ann = ax.annotate(
        "",
        xy=(x_tip, y_tip),
        xytext=(x_pt, y_pt),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=scale),
        zorder=zorder
    )
    try:
        import matplotlib.patheffects as pe
        ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=lw + 1.8, foreground="white")])
    except Exception:
        pass
    return x_tip, y_tip


def _draw_midpoint_flow_arrow(ax, sx: List[float], sy: List[float], color: str, zorder: int = 5):
    """Draws a directional chevron at ~45% arc length along a trajectory curve."""
    if len(sx) < 10:
        return
    cum_d = [0.0]
    for k in range(1, len(sx)):
        cum_d.append(cum_d[-1] + math.hypot(sx[k] - sx[k - 1], sy[k] - sy[k - 1]))
    total_d = cum_d[-1]
    if total_d < 0.4:
        return
    target_d = total_d * 0.45
    idx_m = min(range(len(cum_d)), key=lambda k: abs(cum_d[k] - target_d))
    if 1 <= idx_m < len(sx) - 2:
        dx_m = sx[idx_m + 1] - sx[idx_m - 1]
        dy_m = sy[idx_m + 1] - sy[idx_m - 1]
        if math.hypot(dx_m, dy_m) > 1e-3:
            ax.annotate(
                "",
                xy=(sx[idx_m] + 0.01 * dx_m, sy[idx_m] + 0.01 * dy_m),
                xytext=(sx[idx_m] - 0.01 * dx_m, sy[idx_m] - 0.01 * dy_m),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=13),
                zorder=zorder
            )


# ==============================================================================
# 1. SUMMARY PANEL: <prefix>_trajectory.png
# ==============================================================================

def plot_trajectory_summary_online_style(
    trials: List[Dict[str, Any]],
    output_png: str,
    iso_metrics: Optional[Dict[str, Any]] = None
) -> None:
    """
    Generates the consolidated trajectory summary plot with start & finish heading arrows.
    """
    if not MATPLOTLIB_AVAILABLE or not trials:
        return

    traj_fig, ax_traj = plt.subplots(figsize=(9.5, 9.0))
    ax_traj.set_title("Trajectoire complète — toutes sessions (Caps Départ & Arrivée)", fontweight="bold", fontsize=13)
    ax_traj.set_xlabel("x (m)", fontsize=11)
    ax_traj.set_ylabel("y (m)", fontsize=11)
    ax_traj.grid(True, linestyle="--", alpha=0.7)
    ax_traj.axhline(y=0, color="k", linestyle="-", alpha=0.3)
    ax_traj.axvline(x=0, color="k", linestyle="-", alpha=0.3)

    n_trials = len(trials)
    colors = plt.cm.tab10.colors if n_trials <= 10 else plt.cm.tab20.colors

    all_px = [0.0]
    all_py = [0.0]
    arr_len_start = 0.42
    arr_len_end = 0.34

    for i, tr in enumerate(trials):
        color = colors[i % len(colors)]
        sx = tr["x"]
        sy = tr["y"]
        all_px.extend(sx)
        all_py.extend(sy)

        # Plot any additional repetitions (rep2, rep3) in translucent dashed lines
        for rep_tr in tr.get("reps", []):
            ax_traj.plot(rep_tr["x"], rep_tr["y"], "--", color=color, linewidth=1.1, alpha=0.45, zorder=2)
            all_px.extend(rep_tr["x"])
            all_py.extend(rep_tr["y"])

        th0_str = _format_deg_360(tr["th0"])
        thf_str = f"{math.degrees(tr['thf']):+.1f}°"
        lbl = f"S{i + 1}: ({_fmt_coord(tr['x0'])},{_fmt_coord(tr['y0'])}) | θ₀={th0_str} → θf={thf_str}"

        ax_traj.plot(sx, sy, "-", color=color, linewidth=2.0, label=lbl, zorder=4)
        ax_traj.plot(tr["x0"], tr["y0"], "o", color=color, markeredgecolor="white", markeredgewidth=1.2, markersize=8, zorder=7)
        ax_traj.plot(tr["xf"], tr["yf"], "s", color=color, markeredgecolor="white", markeredgewidth=1.0, markersize=6, zorder=7)

        _draw_midpoint_flow_arrow(ax_traj, sx, sy, color, zorder=5)

        # Start heading arrow
        tx0, ty0 = _draw_heading_arrow(ax_traj, tr["x0"], tr["y0"], tr["th0"], arr_len_start, color, lw=2.6, scale=18, zorder=8)
        # Finish heading arrow
        txf, tyf = _draw_heading_arrow(ax_traj, tr["xf"], tr["yf"], tr["thf"], arr_len_end, color, lw=2.2, scale=15, zorder=9)
        all_px.extend([tx0, txf])
        all_py.extend([ty0, tyf])

    # Target at origin (0, 0, 0) + desired heading arrow
    ax_traj.plot(0, 0, "r*", markersize=16, label="Cible (0,0) | θ*=0°", zorder=10)
    txt, tyt = _draw_heading_arrow(ax_traj, 0.0, 0.0, 0.0, arr_len_start * 1.05, "#d62728", lw=2.5, scale=17, zorder=10, ls="--")
    all_px.append(txt)
    all_py.append(tyt)

    pad = 0.50
    ax_traj.set_xlim(min(all_px) - pad, max(all_px) + pad)
    ax_traj.set_ylim(min(all_py) - pad, max(all_py) + pad)

    ncol = 3 if n_trials > 6 else 2
    font_sz = 8.5
    ax_traj.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=ncol,
        fontsize=font_sz,
        framealpha=0.95,
        edgecolor="#d0d7de"
    )
    ax_traj.set_aspect("equal", adjustable="box")

    traj_fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)
    traj_fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(traj_fig)
    print(f"[Visualizer] Trajectory summary plot saved: {output_png}")


# ==============================================================================
# 2. FULL DASHBOARD PANEL: <prefix>_all.png (3x3 GridSpec)
# ==============================================================================
# 4. REGENERATE INDIVIDUAL SESSION PLOTS (DataLogger 3x3)
# ==============================================================================
# 5. VECTOR SVG MAP (STANDALONE)
# ==============================================================================
# 6. INTERACTIVE HTML DASHBOARD
# ==============================================================================

def generate_html_online_style(
    trials: List[Dict[str, Any]],
    output_html: str,
    iso_metrics: Optional[Dict[str, Any]] = None
) -> None:
    """Generates self-contained interactive web evaluation dashboard."""
    palette = TAB20_HEX if len(trials) > 10 else TAB10_HEX

    trials_json = []
    for i, tr in enumerate(trials):
        trials_json.append({
            "id": i + 1,
            "name": tr["name"],
            "color": palette[i % len(palette)],
            "quadrant": tr["quadrant"],
            "mode": tr["mode"],
            "x0": round(tr["x0"], 2), "y0": round(tr["y0"], 2), "th0_deg": round(math.degrees(tr["th0"]), 1),
            "xf": round(tr["xf"], 2), "yf": round(tr["yf"], 2), "thf_deg": round(math.degrees(tr["thf"]), 1),
            "dist_start": round(tr["dist_start"], 2),
            "final_d": round(tr["final_d"], 3),
            "final_eth_deg": round(tr["final_eth_deg"], 1),
            "duration": round(tr["duration"], 1),
            "success": tr["success"],
            "path_x": [round(px, 3) for px in tr["x"][::max(1, len(tr["x"]) // 70)]],
            "path_y": [round(py, 3) for py in tr["y"][::max(1, len(tr["y"]) // 70)]],
        })

    iso_data = iso_metrics if iso_metrics else compute_iso_from_trials(trials)
    dock_cfg = load_config()["docking_and_iso"]
    ap_limit = float(dock_cfg["iso_ap_limit_m"])
    ao_limit = float(dock_cfg["iso_ao_limit_deg"])

    n_total = int(iso_data.get("n", len(trials)))
    n_succ = int(iso_data.get("n_success", sum(1 for t in trials if t.get("success", False))))
    ap_val = float(iso_data.get("Ap", float("nan")))
    ao_val = float(iso_data.get("Ao_deg", iso_data.get("Ao_abs_deg", float("nan"))))
    rp_val = float(iso_data.get("Rp", float("nan")))
    sl_val = float(iso_data.get("Sl", float("nan")))
    sr_val = float(iso_data.get("success_rate", (100.0 * n_succ / n_total) if n_total > 0 else 0.0))

    is_compliant = (
        n_total > 0
        and n_succ == n_total
        and math.isfinite(ap_val) and ap_val < ap_limit
        and math.isfinite(ao_val) and ao_val < ao_limit
    )
    badge_text = ("Synthèse globale dans les limites du projet" if is_compliant else "Synthèse globale hors des limites du projet") + " (poses regroupées, indicatif ; résultat ISO par pose : iso_metrics_by_scenario.csv)"
    badge_style = (
        "background: #dcffe4; color: #1a7f37; border: 1px solid #2da44e;"
        if is_compliant
        else "background: #ffebe9; color: #cf222e; border: 1px solid #cf222e;"
    )
    sr_color = "#1a7f37" if (n_total > 0 and n_succ == n_total) else "#cf222e"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>LIMO — vue d'ensemble d'une campagne d'amarrage</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #f8f9fa;
      color: #24292f;
      margin: 0;
      padding: 24px;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 2px solid #e1e4e8;
      padding-bottom: 16px;
      margin-bottom: 24px;
    }}
    h1 {{ margin: 0; font-size: 24px; font-weight: bold; }}
    .badge {{
      display: inline-block;
      padding: 4px 12px;
      font-size: 13px;
      font-weight: bold;
      border-radius: 12px;
      background: #dcffe4;
      color: #1a7f37;
      border: 1px solid #2da44e;
    }}
    .kpi-row {{
      display: flex;
      gap: 16px;
      margin-bottom: 24px;
      flex-wrap: wrap;
    }}
    .kpi-card {{
      flex: 1;
      min-width: 180px;
      background: #ffffff;
      border: 1px solid #e1e4e8;
      border-radius: 6px;
      padding: 16px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    .kpi-label {{ font-size: 12px; color: #586069; text-transform: uppercase; font-weight: 600; }}
    .kpi-val {{ font-size: 26px; font-weight: bold; color: #24292f; margin: 6px 0; }}
    .layout {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }}
    .panel {{
      background: #ffffff;
      border: 1px solid #e1e4e8;
      border-radius: 6px;
      padding: 18px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    canvas {{
      width: 100%;
      height: 520px;
      background: #ffffff;
      border: 1px solid #e1e4e8;
      border-radius: 4px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 8px 10px;
      text-align: left;
      border-bottom: 1px solid #e1e4e8;
    }}
    th {{ background: #f6f8fa; font-weight: 600; }}
    tr:hover {{ background: #f6f8fa; }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Metrological Benchmark — AgileX LIMO (ISO 18646-2)</h1>
      <div style="font-size: 13px; color: #586069; margin-top: 4px;">PioneerNN Offline Closed-Loop Evaluation (CERV / ENIB)</div>
    </div>
    <span class="badge" style="{badge_style}">{badge_text}</span>
  </div>

  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-label">Position Accuracy (Ap) — global, poses regroupées</div>
      <div class="kpi-val">{ap_val:.4f} m</div>
      <div style="font-size: 12px; color: {'#1a7f37' if (math.isfinite(ap_val) and ap_val < ap_limit) else '#cf222e'};">Target: &lt; {ap_limit:.3f} m</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Orientation Accuracy (Ao) — global, poses regroupées</div>
      <div class="kpi-val">{ao_val:.2f}°</div>
      <div style="font-size: 12px; color: {'#1a7f37' if (math.isfinite(ao_val) and ao_val < ao_limit) else '#cf222e'};">Target: &lt; {ao_limit:.1f}°</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Repeatability (Rp) — global, poses regroupées</div>
      <div class="kpi-val">{rp_val:.4f} m</div>
      <div style="font-size: 12px; color: #586069;">Std Dev: {sl_val:.4f} m</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Success Rate</div>
      <div class="kpi-val">{sr_val:.1f}%</div>
      <div style="font-size: 12px; color: {sr_color};">{n_succ}/{n_total} trials converged</div>
    </div>
  </div>

  <div class="layout">
    <div class="panel">
      <h2 style="font-size: 16px; margin-top: 0;">Complete Trajectory — All Sessions</h2>
      <canvas id="cv" width="600" height="600"></canvas>
    </div>
    <div class="panel">
      <h2 style="font-size: 16px; margin-top: 0;">Session Log</h2>
      <div style="max-height: 520px; overflow-y: auto;">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Name</th>
              <th>Start (x, y)</th>
              <th>Dist Error</th>
              <th>Final Angle</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="tbl"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const trials = {json.dumps(trials_json)};
    const tbl = document.getElementById("tbl");
    trials.forEach(tr => {{
      const r = document.createElement("tr");
      r.innerHTML = `
        <td style="font-weight:600;"><span style="color:${{tr.color}};">●</span> ${{tr.id}}</td>
        <td>${{tr.name}}</td>
        <td>(${{tr.x0}}, ${{tr.y0}})</td>
        <td>${{tr.final_d}} m</td>
        <td>${{tr.final_eth_deg}}°</td>
        <td><span style="color: ${{tr.success ? '#1a7f37' : '#cf222e'}}; font-weight: 600;">${{tr.success ? 'Success' : 'Failure'}}</span></td>
      `;
      tbl.appendChild(r);
    }});

    const cv = document.getElementById("cv");
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const pad = 40;
    const scale = (W - 2 * pad) / 8.0;
    const cx = W / 2, cy = H / 2;

    function toCv(x, y) {{
      return [cx + x * scale, cy - y * scale];
    }}

    // White background
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = "#e1e4e8";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    for (let v = -4; v <= 4; v++) {{
      if (v === 0) continue;
      const [gx, gy] = toCv(v, v);
      ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, H - pad); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
    }}
    ctx.setLineDash([]);

    // Axes
    ctx.strokeStyle = "rgba(0,0,0,0.3)";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(cx, pad); ctx.lineTo(cx, H - pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, cy); ctx.lineTo(W - pad, cy); ctx.stroke();

    function drawHeadingArrow(x_w, y_w, th_deg, len_m, col) {{
      const th_rad = th_deg * Math.PI / 180.0;
      const [x0, y0] = toCv(x_w, y_w);
      const [x1, y1] = toCv(x_w + len_m * Math.cos(th_rad), y_w + len_m * Math.sin(th_rad));
      const ang = Math.atan2(y1 - y0, x1 - x0);
      const head = 8.5;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 4.2;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - head * Math.cos(ang - 0.45), y1 - head * Math.sin(ang - 0.45));
      ctx.lineTo(x1 - head * Math.cos(ang + 0.45), y1 - head * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
    }}

    // Trajectories & Start/Finish Heading Arrows
    trials.forEach(tr => {{
      ctx.strokeStyle = tr.color;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let k = 0; k < tr.path_x.length; k++) {{
        const [px, py] = toCv(tr.path_x[k], tr.path_y[k]);
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.stroke();

      // Start circle + Start Heading Arrow + Finish Heading Arrow
      const [sx, sy] = toCv(tr.x0, tr.y0);
      ctx.fillStyle = tr.color;
      ctx.beginPath(); ctx.arc(sx, sy, 4.5, 0, 2 * Math.PI); ctx.fill();
      drawHeadingArrow(tr.x0, tr.y0, tr.th0_deg, 0.42, tr.color);
      drawHeadingArrow(tr.xf, tr.yf, tr.thf_deg, 0.34, tr.color);
    }});

    // Red target star (0, 0) + desired heading arrow
    drawHeadingArrow(0.0, 0.0, 0.0, 0.44, "#d73a49");
    ctx.fillStyle = "#d73a49";
    ctx.font = "24px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("★", cx, cy);
  </script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(output_html)), exist_ok=True)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[Visualizer] Interactive HTML dashboard saved: {output_html}")


# ==============================================================================
# 7. MAIN EXECUTION PIPELINE
# ==============================================================================

def generate_all_evaluation_reports(
    batch_dir: str,
    prefix: str = "benchmark",
    output_images_dir: Optional[str] = None,
) -> None:
    """
    Writes the campaign overview: `<prefix>_trajectory.png` (if matplotlib is
    available) and `<prefix>_dashboard.html`.
    """
    if os.path.isdir(os.path.join(batch_dir, "data")) and not glob.glob(os.path.join(batch_dir, "run_*.csv")):
        if output_images_dir is None and os.path.isdir(os.path.join(batch_dir, "images")):
            output_images_dir = os.path.join(batch_dir, "images")
        batch_dir = os.path.join(batch_dir, "data")

    trials = load_benchmark_trials(batch_dir)
    if not trials:
        print(f"[Visualizer] No trials found in {batch_dir}.")
        return

    iso_metrics = compute_iso_from_trials(trials)
    measured_iso = compute_iso_from_measurements(os.path.join(batch_dir, "iso_measurements.csv"))
    if measured_iso:
        # Prefer attained poses measured by the external system over the last odometry sample.
        measured_iso["n_sessions"] = iso_metrics.get("n_sessions", len(trials))
        measured_iso["n_sessions_success"] = iso_metrics.get("n_sessions_success", 0)
        iso_metrics = measured_iso
    img_dir = output_images_dir if output_images_dir else batch_dir
    os.makedirs(img_dir, exist_ok=True)

    generate_html_online_style(trials, os.path.join(img_dir, f"{prefix}_dashboard.html"), iso_metrics)
    if MATPLOTLIB_AVAILABLE:
        plot_trajectory_summary_online_style(trials, os.path.join(img_dir, f"{prefix}_trajectory.png"), iso_metrics)
    print(f"[Visualizer] Campaign overview written to: {img_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Campaign overview: trajectory summary and HTML dashboard.")
    parser.add_argument("--dir", type=str, required=True, help="Campaign folder data/evaluation/test_... (or its data/ folder)")
    parser.add_argument("--images-dir", type=str, default=None, help="Output directory (default: <campaign>/images)")
    parser.add_argument("--prefix", type=str, default="benchmark", help="Prefix of the output files")
    args = parser.parse_args()
    generate_all_evaluation_reports(batch_dir=args.dir, prefix=args.prefix, output_images_dir=args.images_dir)
