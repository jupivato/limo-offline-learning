"""
Report Figures (French captions) for the final report
=====================================================
Generates ONLY the figures and tables used in the final report, as vector PDF
and PNG, into `docs/report_material/` (or --outdir):

  F1  Courbes d'apprentissage (perte d'entraînement / de validation)  --history
  F2  Carte de la politique : expert vs réseau (v et ω dans le repère robot)  --policy
  F3  Trajectoires des 8 poses de départ (une campagne)                --campaign
  F4  Séries temporelles d'un essai (distance, cap, v, ω)              --campaign
  F5  Poses atteintes par pose commandée (barycentre, Ap, cercle Rp)   --campaign / --manual
  T1  Tableau ISO 18646-2 par pose (LaTeX + CSV)                       --campaign / --manual
  F6  Comparaison qualitative de deux ensembles d'essais (ex. hors-ligne vs en ligne) --sessions + --sessions-b
  F7  Trajectoires d'essais réels isolés + tableau T2 (erreur finale odométrique) --sessions

Examples (from the repository root):
  python3 src/visualization/report_figures.py --history models/training_history.json
  python3 src/visualization/report_figures.py --policy
  python3 src/visualization/report_figures.py --campaign data/evaluation/test_AAAA_MM_DD_HH_MM_SS
  python3 src/visualization/report_figures.py --manual mes_mesures.csv --tag robot_reel
"""

from __future__ import annotations

import os
import sys
import csv
import json
import math
import glob
import argparse
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calculus.calculate_iso_metrics import compute_iso_18646_metrics

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _save(fig, outdir: str, name: str) -> None:
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "figures", f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print(f"[report_figures] {name}.pdf / .png")


def _fr(x: float, nd: int) -> str:
    """French decimal comma (no negative zero)."""
    if abs(x) < 0.5 * 10 ** (-nd):
        x = 0.0
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------- F1
def figure_learning_curves(history_paths: List[str], labels: List[str], outdir: str, name: str) -> None:
    fig, axes = plt.subplots(1, len(history_paths), figsize=(5.2 * len(history_paths), 3.6), squeeze=False)
    for ax, path, label in zip(axes[0], history_paths, labels):
        h = json.load(open(path))
        ep = h["epochs"]
        ax.plot(ep, h["train_loss"], color=COLORS[0], label="Entraînement")
        ax.plot(ep, h["val_loss"], color=COLORS[1], linestyle="--", label="Validation")
        i = int(np.argmin(h["val_loss"]))
        ax.scatter([ep[i]], [h["val_loss"][i]], color="black", zorder=5,
                   label=f"Meilleure époque : {ep[i]} (val. {_fr(h['val_loss'][i], 4)})")
        ax.set_xlabel("Époque")
        ax.set_ylabel("Perte pondérée (EQM$_v$ + β·EQM$_ω$)/(1+β)")
        ax.set_title(label)
        ax.legend()
    _save(fig, outdir, name)


# ---------------------------------------------------------------------------- F2
def figure_policy_map(outdir: str, e_theta_deg: float = 0.0, extent: float = 2.0, n: int = 81) -> None:
    with plt.rc_context({"axes.grid": False}):
        _figure_policy_map(outdir, e_theta_deg, extent, n)


def _figure_policy_map(outdir: str, e_theta_deg: float, extent: float, n: int) -> None:
    from src.core.config import load_config
    from src.core.pioneer_nn import PioneerNN
    from src.generate_dataset import expert_rule_based_controller
    cfg = load_config()
    net, kin = cfg["network_and_training"], cfg["kinematics"]
    model = PioneerNN(int(net["input_size"]), int(net["hidden_size"]), int(net["output_size"]), bool(net["use_bias"]))
    model.load_from_json_file(net["weights_path"])
    model.eval()
    xs = np.linspace(-extent, extent, n)
    eth = math.radians(e_theta_deg)
    grids = {k: np.zeros((n, n)) for k in ("ve", "we", "vn", "wn")}
    inputs = []
    for iy, y in enumerate(xs):
        for ix, x in enumerate(xs):
            v, w, _ = expert_rule_based_controller(x, y, eth)
            grids["ve"][iy, ix], grids["we"][iy, ix] = v, w
            inputs.append([x / float(kin["x_max"]), y / float(kin["y_max"]), eth / math.pi])
    import torch
    with torch.no_grad():
        out = model(torch.tensor(inputs, dtype=torch.float32)).numpy()
    grids["vn"] = (out[:, 0] * float(kin["v_max"])).reshape(n, n)
    grids["wn"] = (out[:, 1] * float(kin["w_max"])).reshape(n, n)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained")
    ext = [-extent, extent, -extent, extent]
    rows = [("v (m/s)", "ve", "vn", float(kin["v_max"])), ("ω (rad/s)", "we", "wn", float(kin["w_max"]))]
    for r, (lab, ke, kn, vmax) in enumerate(rows):
        for c, (data, title) in enumerate([(grids[ke], "Expert"), (grids[kn], "Réseau PioneerNN"),
                                           (grids[kn] - grids[ke], "Écart réseau − expert")]):
            ax = axes[r, c]
            ax.grid(False)
            im = ax.imshow(data, origin="lower", extent=ext, cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.plot(0, 0, marker=(3, 0, -90), color="black", markersize=10)
            ax.set_title(f"{title} — {lab}")
            ax.set_xlabel("x cible, repère robot (m)")
            if c == 0:
                ax.set_ylabel("y cible, repère robot (m)")
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"Politique apprise dans le repère du robot (robot à l'origine, orienté vers +x ; écart de cap e_θ = {e_theta_deg:.0f}°)")
    _save(fig, outdir, f"F2_carte_politique_etheta_{int(e_theta_deg)}")


# ------------------------------------------------------------------ campaign IO
def _campaign_data_dir(campaign: str) -> str:
    return os.path.join(campaign, "data") if os.path.isdir(os.path.join(campaign, "data")) else campaign


def _load_params(campaign: str) -> Dict:
    for p in (os.path.join(campaign, "params.json"), os.path.join(os.path.dirname(campaign.rstrip("/")), "params.json")):
        if os.path.exists(p):
            return json.load(open(p))
    return {}


def _read_telemetry(path: str) -> Dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("timestamp", "x", "y", "theta", "e_x", "e_y", "e_theta", "v_lin", "v_ang")}


def _scenarios(campaign: str) -> List[Dict]:
    params = _load_params(campaign)
    sc = params.get("scenarios", [])
    if not sc:
        raise ValueError(f"{campaign}: params.json with 'scenarios' not found")
    return sc


# ---------------------------------------------------------------------------- F3
def figure_trajectories(campaign: str, outdir: str, tag: str) -> None:
    ddir = _campaign_data_dir(campaign)
    scen = _scenarios(campaign)
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    for i, sc in enumerate(scen, start=1):
        files = sorted(glob.glob(os.path.join(ddir, f"*run_{i}_q*.csv")))
        color = COLORS[(i - 1) % len(COLORS)]
        for k, f in enumerate(files):
            t = _read_telemetry(f)
            first = os.path.basename(f).startswith("run_")
            ax.plot(t["x"], t["y"], color=color, linewidth=1.6 if first else 0.6, alpha=1.0 if first else 0.35,
                    label=f"P{i} ({_fr(sc['x0'], 1)} ; {_fr(sc['y0'], 1)} ; {math.degrees(sc['th0']) % 360:.0f}°)" if first else None)
        L = 0.18
        ax.annotate("", xy=(sc["x0"] + L * math.cos(sc["th0"]), sc["y0"] + L * math.sin(sc["th0"])),
                    xytext=(sc["x0"], sc["y0"]), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
    tol = _load_params(campaign).get("parameters", {}).get("dist_tol_m", 0.08)
    ax.add_patch(plt.Circle((0, 0), tol, fill=False, color="black", linestyle="--", label=f"Tolérance d'amarrage ({_fr(tol * 100, 0)} cm)"))
    ax.annotate("", xy=(0.2, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Trajectoires d'amarrage vers le quai (0 ; 0 ; 0°)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _save(fig, outdir, f"F3_trajectoires_{tag}")


# ---------------------------------------------------------------------------- F4
def figure_time_series(campaign: str, outdir: str, tag: str, runs: List[int]) -> None:
    ddir = _campaign_data_dir(campaign)
    scen = _scenarios(campaign)
    fig, axes = plt.subplots(2, len(runs), figsize=(6.4 * len(runs), 6.4), squeeze=False, sharex="col", layout="constrained")
    for c, i in enumerate(runs):
        f = sorted(glob.glob(os.path.join(ddir, f"run_{i}_q*.csv")))
        if not f:
            raise FileNotFoundError(f"run_{i}_q*.csv not found in {ddir}")
        t = _read_telemetry(f[0])
        tt = t["timestamp"] - t["timestamp"][0]
        sc = scen[i - 1]
        ax = axes[0, c]
        ax.plot(tt, np.hypot(t["e_x"], t["e_y"]) * 100, color=COLORS[0], label="Distance au quai (cm)")
        ax2 = ax.twinx()
        ax2.plot(tt, np.degrees(np.abs([_wrap(a) for a in t["e_theta"]])), color=COLORS[1], label="|écart de cap| (°)")
        ax2.grid(False)
        ax.set_ylabel("Distance (cm)")
        ax2.set_ylabel("|e_θ| (°)")
        ax.set_title(f"P{i} : départ ({_fr(sc['x0'], 1)} ; {_fr(sc['y0'], 1)} ; {math.degrees(sc['th0']) % 360:.0f}°)")
        lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
        ax.legend(lines, [l.get_label() for l in lines], loc="upper right")
        ax = axes[1, c]
        ax.plot(tt, t["v_lin"], color=COLORS[2], label="v (m/s)")
        ax.plot(tt, t["v_ang"], color=COLORS[3], label="ω (rad/s)")
        ax.set_xlabel("Temps (s)")
        ax.set_ylabel("Commande")
        ax.legend(loc="upper right")
    _save(fig, outdir, f"F4_series_temporelles_{tag}")


# ------------------------------------------------------------ measurements / ISO
def _load_measurements(path: str) -> Tuple[List[str], Dict[str, List[Dict]]]:
    order, groups = [], defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        if r["point"] not in groups:
            order.append(r["point"])
        groups[r["point"]].append(r)
    return order, groups


def _num(v) -> Optional[float]:
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _iso_rows(order: List[str], groups: Dict[str, List[Dict]]) -> List[Dict]:
    out = []
    for i, p in enumerate(order, start=1):
        g = groups[p]
        xc, yc, oc = _num(g[0]["xc"]), _num(g[0]["yc"]), _num(g[0]["oc_deg"])
        # Every measured attained pose enters the metrics; successes are counted separately.
        measured = [r for r in g if _num(r["x"]) is not None and _num(r["y"]) is not None and _num(r["theta_deg"]) is not None]
        n_ok = sum(1 for r in g if str(r.get("reached", "True")).lower() not in ("false", "0"))
        pts = [{"xf": _num(r["x"]), "yf": _num(r["y"]), "thf": math.radians(_num(r["theta_deg"]))} for r in measured]
        m = compute_iso_18646_metrics(pts, xc, yc, math.radians(oc)) if pts else None
        start = (_num(g[0].get("start_x")), _num(g[0].get("start_y")), _num(g[0].get("start_theta_deg")))
        out.append({"idx": i, "point": p, "xc": xc, "yc": yc, "oc": oc, "n": len(g), "n_ok": n_ok,
                    "pts": pts, "m": m, "start": start})
    return out


# ---------------------------------------------------------------------------- F5
def figure_iso_points(rows: List[Dict], outdir: str, tag: str) -> None:
    rows = [r for r in rows if r["m"]]
    ncol = 4
    nrow = math.ceil(len(rows) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.9 * nrow + 0.6), squeeze=False, layout="constrained")
    for ax in axes.flat[len(rows):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows):
        m = r["m"]
        xs = np.array([p["xf"] for p in r["pts"]]) - r["xc"]
        ys = np.array([p["yf"] for p in r["pts"]]) - r["yc"]
        xb, yb = m["x_bar"] - r["xc"], m["y_bar"] - r["yc"]
        ax.scatter(xs * 100, ys * 100, s=14, color=COLORS[0], alpha=0.7, label="Poses atteintes")
        ax.scatter([0], [0], marker="+", s=120, color="black", label="Pose commandée")
        ax.scatter([xb * 100], [yb * 100], marker="x", s=60, color=COLORS[1], label="Barycentre")
        ax.add_patch(plt.Circle((xb * 100, yb * 100), m["Rp"] * 100, fill=False, color=COLORS[1], linestyle="--", label="Cercle Rp"))
        ax.plot([0, xb * 100], [0, yb * 100], color=COLORS[2], linewidth=1.2, label="Ap")
        lim = max(1.0, 1.3 * max(np.abs(np.r_[xs, ys, xb, yb]).max() * 100, (math.hypot(xb, yb) + m["Rp"]) * 100))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Δx (cm)")
        ax.set_ylabel("Δy (cm)")
        ax.set_title(f"P{r['idx']} — Ap {_fr(m['Ap'] * 100, 1)} cm, Rp {_fr(m['Rp'] * 100, 1)} cm\n"
                     f"Ao {_fr(m['Ao_abs_deg'], 1)}°, Ro {_fr(m['Ro_deg'], 1)}° (n = {m['n']})", fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0))  # below the axes (matplotlib 3.5)
    fig.suptitle("Poses atteintes autour de chaque pose commandée (ISO 18646-2)")
    _save(fig, outdir, f"F5_poses_atteintes_iso_{tag}")


# ---------------------------------------------------------------------------- T1
def table_iso(rows: List[Dict], outdir: str, tag: str, caption_source: str) -> None:
    os.makedirs(os.path.join(outdir, "tables"), exist_ok=True)
    csv_path = os.path.join(outdir, "tables", f"T1_tableau_iso_{tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pose", "point", "start_x", "start_y", "start_theta_deg", "n", "n_succes", "Ap_cm", "Rp_cm", "Ao_deg", "Ro_deg"])
        for r in rows:
            m = r["m"] or {}
            w.writerow([f"P{r['idx']}", r["point"], *r["start"], r["n"], r["n_ok"],
                        round(m.get("Ap", float("nan")) * 100, 2), round(m.get("Rp", float("nan")) * 100, 2),
                        round(m.get("Ao_abs_deg", float("nan")), 2), round(m.get("Ro_deg", float("nan")), 2)])
    tex = [
        "% Généré par src/visualization/report_figures.py — ne pas éditer à la main",
        "\\begin{table}[htbp]",
        "  \\centering",
        f"  \\caption{{Caractéristiques de pose ISO 18646-2 par pose de départ ({caption_source}).}}",
        f"  \\label{{tab:iso_{tag}}}",
        "  \\begin{tabular}{lcccccc}",
        "    \\hline",
        "    Pose & Départ $(x_0 ; y_0 ; \\theta_0)$ & Succès & $A_p$ (cm) & $R_p$ (cm) & $A_o$ ($^\\circ$) & $R_o$ ($^\\circ$) \\\\",
        "    \\hline",
    ]
    for r in rows:
        m = r["m"]
        sx, sy, st = r["start"]
        start = (f"$({_fr(sx, 1)} ; {_fr(sy, 1)} ; {st % 360:.0f}^\\circ)$".replace(",", "{,}")
                 if None not in r["start"] else "--")  # {,} = decimal comma without math spacing
        vals = (f"{_fr(m['Ap'] * 100, 2)} & {_fr(m['Rp'] * 100, 2)} & {_fr(m['Ao_abs_deg'], 2)} & {_fr(m['Ro_deg'], 2)}"
                if m else "-- & -- & -- & --")
        tex.append(f"    P{r['idx']} & {start} & {r['n_ok']}/{r['n']} & {vals} \\\\")
    tex += ["    \\hline", "  \\end{tabular}", "\\end{table}", ""]
    tex_path = os.path.join(outdir, "tables", f"T1_tableau_iso_{tag}.tex")
    open(tex_path, "w", encoding="utf-8").write("\n".join(tex))
    print(f"[report_figures] T1_tableau_iso_{tag}.tex / .csv")



# ------------------------------------------------------------------- F6 / F7
def _session_csv(path: str) -> Optional[str]:
    """A trial folder (test_*/data/*.csv), an online run folder (*.csv) or a CSV file."""
    if os.path.isfile(path):
        return path
    for pattern in ("data/eval_*.csv", "data/run_*.csv", "training_session_*.csv", "*.csv"):
        found = sorted(glob.glob(os.path.join(path, pattern)))
        if found:
            return found[0]
    return None


def _plot_sessions(ax, paths: List[str]) -> List[Dict]:
    rows = []
    for k, path in enumerate(paths):
        f = _session_csv(path)
        if f is None:
            continue
        t = _read_telemetry(f)
        color = COLORS[k % len(COLORS)]
        ax.plot(t["x"], t["y"], color=color, linewidth=1.4)
        x0, y0, th0 = t["x"][0], t["y"][0], t["theta"][0]
        L = 0.18
        ax.annotate("", xy=(x0 + L * math.cos(th0), y0 + L * math.sin(th0)), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
        ax.plot(t["x"][-1], t["y"][-1], "o", color=color, markersize=4)
        tx, ty = t["x"][0] - t["e_x"][0], t["y"][0] - t["e_y"][0]
        rows.append({
            "essai": k + 1, "fichier": os.path.relpath(f, os.path.dirname(os.path.dirname(f))),
            "x0": x0, "y0": y0, "theta0_deg": math.degrees(th0) % 360,
            "d_final_cm": math.hypot(t["e_x"][-1], t["e_y"][-1]) * 100,
            "e_theta_final_deg": abs(math.degrees(_wrap(t["e_theta"][-1]))),
            "duree_s": t["timestamp"][-1] - t["timestamp"][0],
        })
        if k == 0:
            ax.plot(tx, ty, "k+", markersize=14, mew=2)
    ax.add_patch(plt.Circle((0, 0), 0.08, fill=False, color="black", linestyle="--"))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return rows


def figure_sessions(paths: List[str], outdir: str, tag: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    rows = _plot_sessions(ax, paths)
    ax.set_title(title)
    _save(fig, outdir, f"F7_trajectoires_{tag}")
    os.makedirs(os.path.join(outdir, "tables"), exist_ok=True)
    with open(os.path.join(outdir, "tables", f"T2_essais_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tex = ["% Généré par src/visualization/report_figures.py — ne pas éditer à la main",
           "\\begin{table}[htbp]", "  \\centering",
           f"  \\caption{{{title} : erreur finale mesurée par l'odométrie du robot (un essai par pose, ce ne sont pas des métriques ISO 18646-2).}}",
           f"  \\label{{tab:essais_{tag}}}",
           "  \\begin{tabular}{cccc}", "    \\hline",
           "    Essai & Départ $(x_0 ; y_0 ; \\theta_0)$ & Distance finale (cm) & Écart de cap final (°) \\\\", "    \\hline"]
    for r in rows:
        tex.append(f"    {r['essai']} & " + f"$({_fr(r['x0'], 2)} ; {_fr(r['y0'], 2)} ; {r['theta0_deg']:.0f}^\\circ)$".replace(",", "{,}") + " & "
                   f"{_fr(r['d_final_cm'], 1)} & {_fr(r['e_theta_final_deg'], 1)} \\\\")
    tex += ["    \\hline", "  \\end{tabular}", "\\end{table}", ""]
    open(os.path.join(outdir, "tables", f"T2_essais_{tag}.tex"), "w", encoding="utf-8").write("\n".join(tex))
    print(f"[report_figures] T2_essais_{tag}.tex / .csv")


def figure_compare(paths_a: List[str], paths_b: List[str], label_a: str, label_b: str, outdir: str, tag: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    _plot_sessions(axes[0], paths_a)
    axes[0].set_title(label_a)
    _plot_sessions(axes[1], paths_b)
    axes[1].set_title(label_b)
    fig.suptitle("Comparaison qualitative des trajectoires (robot réel, odométrie)")
    _save(fig, outdir, f"F6_comparaison_{tag}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Figures and tables for the final report (French captions).")
    ap.add_argument("--outdir", default=os.path.join(_project_root, "docs", "report_material"))
    ap.add_argument("--history", nargs="+", help="training_history JSON file(s) -> F1")
    ap.add_argument("--history-labels", nargs="+", help="Titles for the --history panels")
    ap.add_argument("--policy", action="store_true", help="Policy map expert vs network -> F2 (differential model)")
    ap.add_argument("--policy-etheta", nargs="+", type=float, default=[0.0], help="Heading errors (deg) for F2")
    ap.add_argument("--campaign", help="Campaign folder data/evaluation/test_... -> F3, F4, F5, T1")
    ap.add_argument("--runs", nargs="+", type=int, default=[1, 5], help="Scenario numbers shown in F4")
    ap.add_argument("--manual", help="Measurement sheet (docs/iso_manual_measurements_template.csv format) -> F5, T1")
    ap.add_argument("--sessions", nargs="+", help="Trial folders/CSVs (e.g. real-robot test_* folders) -> F7 + T2, or set A of F6")
    ap.add_argument("--sessions-b", nargs="+", help="Second set of trial folders/CSVs -> F6 comparison with --sessions")
    ap.add_argument("--title", default="Essais sur robot réel", help="Title of F7 / label of set A in F6")
    ap.add_argument("--title-b", default="Ensemble B", help="Label of set B in F6")
    ap.add_argument("--tag", default=None, help="Suffix of the output file names (default: gazebo / robot_reel)")
    a = ap.parse_args()
    out = a.outdir if os.path.isabs(a.outdir) else os.path.join(_project_root, a.outdir)

    if a.history:
        labels = a.history_labels or [os.path.splitext(os.path.basename(h))[0] for h in a.history]
        figure_learning_curves(a.history, labels, out, f"F1_courbes_apprentissage{('_' + a.tag) if a.tag else ''}")
    if a.policy:
        for e in a.policy_etheta:
            figure_policy_map(out, e)
    if a.campaign:
        tag = a.tag or "gazebo"
        figure_trajectories(a.campaign, out, tag)
        figure_time_series(a.campaign, out, tag, a.runs)
        order, groups = _load_measurements(os.path.join(_campaign_data_dir(a.campaign), "iso_measurements.csv"))
        rows = _iso_rows(order, groups)
        source = rows[0] and groups[order[0]][0].get("source", "")
        figure_iso_points(rows, out, tag)
        table_iso(rows, out, tag, "Gazebo, pose mesurée par la vérité terrain du simulateur" if "gazebo" in str(source) else f"mesure : {source}")
    if a.sessions and a.sessions_b:
        figure_compare(a.sessions, a.sessions_b, a.title, a.title_b, out, a.tag or "comparaison")
    elif a.sessions:
        figure_sessions(a.sessions, out, a.tag or "robot_reel", a.title)
    if a.manual:
        tag = a.tag or "robot_reel"
        order, groups = _load_measurements(a.manual)
        rows = _iso_rows(order, groups)
        figure_iso_points(rows, out, tag)
        table_iso(rows, out, tag, "robot réel, poses mesurées au sol")


if __name__ == "__main__":
    main()
