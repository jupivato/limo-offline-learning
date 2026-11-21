"""
Offline Behavioral Cloning Training Pipeline for AgileX LIMO (PioneerNN)
========================================================================
Supervised offline imitation learning engine training the PioneerNN 
controller on the balanced dataset (data/dataset.csv, 6 columns with group_id).

Key Points:
-----------
1. Single Source of Truth: every training hyperparameter (optimizer, per-group
   learning rates and weight decays, batch size, loss weights, split, seed) is
   read from the `network_and_training` block of `config.json`, and the values
   actually used are recorded in `training_params.json`.
2. Multiscale Initialization: random hidden-layer directions with log-spaced
   scales (anisotropic between the x/y inputs and the heading input), so the
   1,000 hidden units cover far-field, braking and terminal zones.
3. Origin Stationarity: without bias the network gives MLP(0) == 0 exactly; with
   bias, the output bias is re-synchronized after every step as
   `b_o = -W_o · tanh(b_h)`, which also gives MLP(0) == 0 exactly.
4. Loss: the optimized loss is a near-dock weighted MSE
   (weights `loss_weight_v` / `loss_weight_w`, decay `loss_near_dock_scale`).
   `beta` only weights the angular term of the *reported* Train/Val loss.

Project: LIMO Offline Learning (CERV / Lab-STICC / ENIB)
Standards: ROS REP-103 & ISO 18646-2
"""

from __future__ import annotations

import os
import sys
import csv
import json
import time
import math
import shutil
from datetime import datetime
from typing import Tuple, List, Dict, Any, Optional

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.core.config import load_config
from src.core.pioneer_nn import PioneerNN, recast_angle

_CFG = load_config()
_KIN = _CFG["kinematics"]
_EXP = _CFG["expert_and_dataset"]
_NET = _CFG["network_and_training"]

INPUT_SIZE = int(_NET["input_size"])
HIDDEN_SIZE = int(_NET["hidden_size"])
OUTPUT_SIZE = int(_NET["output_size"])
USE_BIAS = bool(_NET["use_bias"])

EPOCHS = int(_NET["epochs"])
BATCH_SIZE = int(_NET["batch_size"])
BETA = float(_NET["beta"])

V_MAX = float(_KIN["v_max"])
W_MAX = float(_KIN["w_max"])
X_MAX = float(_KIN["x_max"])
Y_MAX = float(_KIN["y_max"])

DATASET_CSV = _EXP["dataset_csv"]
OUTPUT_WEIGHTS = _NET["primary_weights_path"]
OUTPUT_HISTORY = _NET["history_path"]


def build_multiscale_1000_unit_pioneer_nn(hidden_size: int, use_bias: bool, seed: int) -> PioneerNN:
    """
    Initializes a 1,000-neuron PioneerNN with random anisotropic multiscale receptive
    fields matching the physical aspect ratio of the inputs (5.0 m Cartesian arena vs
    pi rad heading) and small random output weights, ready for end-to-end supervised
    learning from `data/dataset.csv`.
    """
    torch.manual_seed(seed)
    model = PioneerNN(input_size=INPUT_SIZE, hidden_size=hidden_size, output_size=OUTPUT_SIZE, use_bias=use_bias)
    with torch.no_grad():
        xy_dirs = torch.randn(hidden_size, 2)
        xy_dirs = xy_dirs / torch.norm(xy_dirs, dim=1, keepdim=True).clamp(min=1e-6)
        xy_scales = torch.logspace(0.2, 2.35, hidden_size).unsqueeze(1)
        w_xy = xy_dirs * xy_scales
        w_th = torch.randn(hidden_size, 1) * torch.logspace(0.0, 1.30, hidden_size).unsqueeze(1)
        model.hidden.weight.copy_(torch.cat([w_xy, w_th], dim=1))
        model.output.weight.copy_(torch.randn(2, hidden_size) * 0.002)
        if use_bias:
            bh_scale = torch.linspace(0.50, 0.0, hidden_size)
            model.hidden.bias.copy_(torch.randn(hidden_size) * bh_scale)
            model.output.bias.copy_(-(model.output.weight @ torch.tanh(model.hidden.bias)))
    return model


class WeightedMSELoss(nn.Module):
    """
    Weighted Mean Squared Error Loss:
        Loss = (MSE(v_pred, v_target) + beta * MSE(w_pred, w_target)) / (1.0 + beta)
    """

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_lin = torch.mean((pred[:, 0] - target[:, 0]) ** 2)
        loss_ang = torch.mean((pred[:, 1] - target[:, 1]) ** 2)
        return (loss_lin + self.beta * loss_ang) / (1.0 + self.beta)


def load_dataset_samples(csv_file_path: str) -> Tuple[List[List[float]], List[List[float]], List[int]]:
    """
    Loads supervisory samples from dataset CSV, normalizes the 3 input features
    and 2 target velocities into [-1.0, +1.0], and returns the `group_id` of every
    sample (jittered copies share the group of their base state).
    """
    if not os.path.exists(csv_file_path):
        candidate = os.path.join(_project_root, csv_file_path)
        if not os.path.exists(candidate):
            raise FileNotFoundError(f"Dataset CSV not found: {csv_file_path}")
        csv_file_path = candidate

    inputs, targets, groups = [], [], []
    with open(csv_file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "group_id" not in (reader.fieldnames or []):
            raise ValueError(
                f"{csv_file_path} has no 'group_id' column (needed for a leak-free "
                f"train/validation split). Regenerate it with: python3 src/generate_dataset.py"
            )
        for row in reader:
            try:
                xr = float(row.get("x_target_robot", row.get("x_r", 0.0)))
                yr = float(row.get("y_target_robot", row.get("y_r", 0.0)))
                thr = float(row.get("theta_robot", row.get("theta_r", 0.0)))
                raw_v = float(row.get("v_robot", row.get("v_r", 0.0)))
                raw_w = float(row.get("w_robot", row.get("w_r", 0.0)))

                in_0 = max(-1.0, min(1.0, xr / X_MAX))
                in_1 = max(-1.0, min(1.0, yr / Y_MAX))
                thr_norm = recast_angle(thr)
                in_2 = max(-1.0, min(1.0, thr_norm / math.pi))

                norm_v = max(-1.0, min(1.0, raw_v / V_MAX))
                norm_w = max(-1.0, min(1.0, raw_w / W_MAX))

                gid = int(row["group_id"])
                inputs.append([in_0, in_1, in_2])
                targets.append([norm_v, norm_w])
                groups.append(gid)
            except (KeyError, ValueError):
                continue

    if not inputs:
        raise ValueError(f"No valid data samples found in: {csv_file_path}")

    return inputs, targets, groups


def group_train_val_split(groups: List[int], train_fraction: float, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Leak-free train/validation split: whole groups (a unique state and its jittered
    copies) are assigned to one side. Groups are permuted with `seed`; when every
    group has a single sample this is exactly a per-row random split.
    """
    rows_of: Dict[int, List[int]] = {}
    for idx, gid in enumerate(groups):
        rows_of.setdefault(gid, []).append(idx)
    group_ids = list(rows_of.keys())
    torch.manual_seed(seed)
    gperm = torch.randperm(len(group_ids)).tolist()
    n_train_groups = int(train_fraction * len(group_ids))
    train_idx = [i for g in gperm[:n_train_groups] for i in rows_of[group_ids[g]]]
    val_idx = [i for g in gperm[n_train_groups:] for i in rows_of[group_ids[g]]]
    return torch.tensor(train_idx, dtype=torch.long), torch.tensor(val_idx, dtype=torch.long)


def _train_with_torch(
    inputs: List[List[float]],
    targets: List[List[float]],
    groups: List[int],
    weights_output_path: str,
    history_output_path: str,
    epochs: int,
    batch_size: int,
    beta: float,
    use_bias: bool,
    train_cfg: Dict[str, Any],
    hidden_size: int = HIDDEN_SIZE,
    use_scheduler: bool = True
) -> Dict[str, Any]:
    """
    Executes offline training and validation on the 1,000-unit PioneerNN.
    `train_cfg` is the `network_and_training` block of `config.json` (with any
    command-line overrides already applied).
    """
    X = torch.tensor(inputs, dtype=torch.float32)
    Y = torch.tensor(targets, dtype=torch.float32)

    wv_far, wv_near = (float(v) for v in train_cfg["loss_weight_v"])
    ww_far, ww_near = (float(v) for v in train_cfg["loss_weight_w"])
    loss_norm = float(train_cfg["loss_normalizer"])
    spread_gain, spread_floor = (float(v) for v in train_cfg["reg_spread"])
    origin_gain_v, origin_gain_w = (float(v) for v in train_cfg["reg_origin"])

    dist_n = torch.hypot(X[:, 0], X[:, 1])
    near_dock = torch.exp(-dist_n / float(train_cfg["loss_near_dock_scale"]))
    wv_all = wv_far + wv_near * near_dock
    ww_all = ww_far + ww_near * near_dock

    total_samples = len(X)
    seed = int(train_cfg["seed"])
    train_idx, val_idx = group_train_val_split(groups, float(train_cfg["val_split"]), seed)
    train_size, val_size = len(train_idx), len(val_idx)

    train_loader = DataLoader(
        TensorDataset(X[train_idx], Y[train_idx], wv_all[train_idx], ww_all[train_idx]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(TensorDataset(X[val_idx], Y[val_idx]), batch_size=256, shuffle=False)
    print(f"Sample Partition     : {total_samples:,} total (Train: {train_size:,} | Validation: {val_size:,})\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_multiscale_1000_unit_pioneer_nn(hidden_size=hidden_size, use_bias=use_bias, seed=seed)
    model.to(device)

    criterion = WeightedMSELoss(beta=beta)
    param_groups = [
        {"params": [model.hidden.weight], "lr": float(train_cfg["lr_hidden"]), "weight_decay": float(train_cfg["wd_hidden"])},
        {"params": [model.output.weight], "lr": float(train_cfg["lr_output"]), "weight_decay": float(train_cfg["wd_output"])},
    ]
    if use_bias:
        param_groups.append({"params": [model.hidden.bias], "lr": float(train_cfg["lr_bias"]), "weight_decay": float(train_cfg["wd_bias"])})

    optimizer_name = str(train_cfg["optimizer"]).lower()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(param_groups, momentum=float(train_cfg["momentum"]))
    else:
        raise ValueError(f"config.json: network_and_training.optimizer must be 'adamw' or 'sgd' (got '{optimizer_name}')")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(train_cfg["scheduler_eta_min"])) if use_scheduler else None

    history = {
        "optimizer": "AdamW" if optimizer_name == "adamw" else f"SGD (momentum={float(train_cfg['momentum'])})",
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_loss_v": [],
        "train_loss_w": [],
        "val_loss_v": [],
        "val_loss_w": [],
        "acc_v": [],
        "acc_w": [],
        "acc_joint": [],
        "learning_rate": []
    }

    best_val_loss = float("inf")
    best_epoch = 1
    best_val_v = 0.0
    best_val_w = 0.0
    best_acc_v = 0.0
    best_acc_w = 0.0
    best_acc_joint = 0.0
    best_weights_json = model.save_weights_to_json()
    start_time = time.time()

    print("-" * 96)
    print(f"{'Epoch':^8} | {'Train Loss':^12} | {'Val Loss':^12} | {'Val MSE (v / w)':^19} | {'Acc (v / w / joint)':^23} | {'LR':^8}")
    print("-" * 96)

    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0
        running_train_v = 0.0
        running_train_w = 0.0
        n_train_batches = 0

        for bx, by, bwv, bww in train_loader:
            bx, by, bwv, bww = bx.to(device), by.to(device), bwv.to(device), bww.to(device)
            optimizer.zero_grad()
            if use_bias:
                h = torch.tanh(bx @ model.hidden.weight.t() + model.hidden.bias)
                h0 = torch.tanh(model.hidden.bias)
                pred = torch.tanh((h - h0) @ model.output.weight.t())
            else:
                pred = model(bx)

            err_v = (pred[:, 0] - by[:, 0]) ** 2
            err_w = (pred[:, 1] - by[:, 1]) ** 2
            data_loss = torch.mean(bwv * err_v + bww * err_w) / loss_norm
            onorms = torch.norm(model.output.weight, dim=0)
            spread_reg = spread_gain * torch.mean((onorms - spread_floor).clamp(max=0.0) ** 2)
            if use_bias:
                origin_reg = (
                    origin_gain_v * torch.sum((model.output.weight[0] * h0) ** 2)
                    + origin_gain_w * torch.sum((model.output.weight[1] * h0) ** 2)
                )
            else:
                origin_reg = 0.0
            loss = data_loss + spread_reg + origin_reg
            loss.backward()
            optimizer.step()

            if use_bias:
                with torch.no_grad():
                    h0_post = torch.tanh(model.hidden.bias)
                    model.output.bias.copy_(-(model.output.weight @ h0_post))

            with torch.no_grad():
                running_train_loss += criterion(pred, by).item()
                running_train_v += torch.mean(err_v).item()
                running_train_w += torch.mean(err_w).item()
            n_train_batches += 1

        avg_train_loss = running_train_loss / max(1, n_train_batches)
        avg_train_v = running_train_v / max(1, n_train_batches)
        avg_train_w = running_train_w / max(1, n_train_batches)

        model.eval()
        running_val_loss = 0.0
        running_val_v = 0.0
        running_val_w = 0.0
        n_val_batches = 0
        correct_v, correct_w, correct_joint, total_val = 0, 0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                running_val_loss += criterion(pred, by).item()
                running_val_v += torch.mean((pred[:, 0] - by[:, 0]) ** 2).item()
                running_val_w += torch.mean((pred[:, 1] - by[:, 1]) ** 2).item()
                n_val_batches += 1

                v_dec = torch.where(pred[:, 0] > 0.15, 1.0, torch.where(pred[:, 0] < -0.15, -1.0, 0.0))
                w_dec = torch.where(pred[:, 1] > 0.15, 1.0, torch.where(pred[:, 1] < -0.15, -1.0, 0.0))
                by_v_dec = torch.where(by[:, 0] > 0.15, 1.0, torch.where(by[:, 0] < -0.15, -1.0, 0.0))
                by_w_dec = torch.where(by[:, 1] > 0.15, 1.0, torch.where(by[:, 1] < -0.15, -1.0, 0.0))
                match_v = (v_dec == by_v_dec)
                match_w = (w_dec == by_w_dec)
                correct_v += match_v.sum().item()
                correct_w += match_w.sum().item()
                correct_joint += (match_v & match_w).sum().item()
                total_val += len(by)

        avg_val_loss = running_val_loss / max(1, n_val_batches)
        avg_val_v = running_val_v / max(1, n_val_batches)
        avg_val_w = running_val_w / max(1, n_val_batches)
        acc_v_pct = 100.0 * correct_v / max(1, total_val)
        acc_w_pct = 100.0 * correct_w / max(1, total_val)
        acc_joint_pct = 100.0 * correct_joint / max(1, total_val)

        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        history["epochs"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["train_loss_v"].append(avg_train_v)
        history["train_loss_w"].append(avg_train_w)
        history["val_loss_v"].append(avg_val_v)
        history["val_loss_w"].append(avg_val_w)
        history["acc_v"].append(acc_v_pct)
        history["acc_w"].append(acc_w_pct)
        history["acc_joint"].append(acc_joint_pct)
        history["learning_rate"].append(current_lr)

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            acc_str = f"{acc_v_pct:.1f}% / {acc_w_pct:.1f}% / {acc_joint_pct:.1f}%"
            val_split_str = f"{avg_val_v:.4f} / {avg_val_w:.4f}"
            print(f"{epoch:^8d} | {avg_train_loss:^12.5f} | {avg_val_loss:^12.5f} | {val_split_str:^19} | {acc_str:^23} | {current_lr:^8.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_val_v = avg_val_v
            best_val_w = avg_val_w
            best_acc_v = acc_v_pct
            best_acc_w = acc_w_pct
            best_acc_joint = acc_joint_pct
            best_weights_json = model.save_weights_to_json()

    print("-" * 96)
    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.2f} s:")
    print(f"  • Final Train Loss       : {avg_train_loss:.5f}  (weighted loss (MSE_v + beta*MSE_w)/(1+beta))")
    print(f"  • Best Val Loss          : {best_val_loss:.5f} (Epoch {best_epoch})")
    print(f"  • Validation Breakdown   : MSE(v) = {best_val_v:.4f} | MSE(w) = {best_val_w:.4f}")
    print(f"  • Decision Accuracies    : v = {best_acc_v:.1f}% | w = {best_acc_w:.1f}% | Joint = {best_acc_joint:.1f}%")

    os.makedirs(os.path.dirname(os.path.abspath(weights_output_path)), exist_ok=True)
    with open(weights_output_path, "w", encoding="utf-8") as f:
        json.dump(best_weights_json, f, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(history_output_path)), exist_ok=True)
    with open(history_output_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {"best_val_loss": best_val_loss, "history": history, "weights_file": weights_output_path}


def train_offline(
    dataset_path: Optional[str] = None,
    weights_output_path: Optional[str] = None,
    history_output_path: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    momentum: Optional[float] = None,
    beta: Optional[float] = None,
    hidden_size: Optional[int] = None,
    use_adamw: Optional[bool] = None,
    use_bias: Optional[bool] = None,
    use_scheduler: bool = True,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Main orchestration routine for offline training.
    """
    cfg = load_config(config_path)
    exp_cfg = cfg["expert_and_dataset"]
    net_cfg = cfg["network_and_training"]

    default_output = weights_output_path is None  # mirror + shared plot only for the published model
    dataset_path = dataset_path or exp_cfg["dataset_csv"]
    weights_output_path = weights_output_path or net_cfg["primary_weights_path"]
    history_output_path = history_output_path or net_cfg["history_path"]
    epochs = int(epochs if epochs is not None else net_cfg["epochs"])
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1 (got {epochs})")
    batch_size = int(batch_size if batch_size is not None else net_cfg["batch_size"])
    beta = float(beta if beta is not None else net_cfg["beta"])
    hidden_size = int(hidden_size if hidden_size is not None else net_cfg["hidden_size"])
    use_bias = bool(use_bias if use_bias is not None else net_cfg["use_bias"])

    # Effective training configuration = config.json + command-line overrides.
    train_cfg: Dict[str, Any] = dict(net_cfg)
    if learning_rate is not None:
        # --lr sets the hidden-layer rate; the other groups keep their config ratio.
        ratio = float(learning_rate) / float(net_cfg["lr_hidden"])
        for key in ("lr_hidden", "lr_output", "lr_bias"):
            train_cfg[key] = float(net_cfg[key]) * ratio
    if momentum is not None:
        train_cfg["momentum"] = float(momentum)
    if use_adamw is not None:
        train_cfg["optimizer"] = "adamw" if use_adamw else "sgd"

    weights_output_path = weights_output_path if os.path.isabs(weights_output_path) else os.path.join(_project_root, weights_output_path)
    history_output_path = history_output_path if os.path.isabs(history_output_path) else os.path.join(_project_root, history_output_path)

    print("\n" + "=" * 78)
    print("   PIONEER-NN OFFLINE BEHAVIORAL CLONING TRAINING PIPELINE")
    print("=" * 78)
    print(f"Dataset Path         : {dataset_path}")
    print(f"Architecture         : PioneerNN ({INPUT_SIZE} inputs -> {hidden_size} hidden [Tanh] -> {OUTPUT_SIZE} outputs [Tanh])")
    print(f"Bias Parameter       : {use_bias} (MLP(0) == 0 enforced {'by output-bias sync' if use_bias else 'by bias-free layers'})")
    print(f"Training Epochs      : {epochs}")
    print(f"Mini-Batch Size      : {batch_size}")
    print(f"Optimizer            : {str(train_cfg['optimizer']).upper()} | lr (hidden/output/bias) = "
          f"{float(train_cfg['lr_hidden']):g} / {float(train_cfg['lr_output']):g} / {float(train_cfg['lr_bias']):g}")
    print(f"Primary Weights Out  : {weights_output_path}")
    print("=" * 78 + "\n")

    inputs, targets, groups = load_dataset_samples(dataset_path)
    n_groups = len(set(groups))

    result = _train_with_torch(
        inputs, targets, groups, weights_output_path, history_output_path,
        epochs=epochs, batch_size=batch_size, beta=beta, use_bias=use_bias,
        train_cfg=train_cfg, hidden_size=hidden_size, use_scheduler=use_scheduler
    )

    print(f"[Success] Synaptic weights saved to: {weights_output_path}")

    if default_output:
        # The execution scripts read `weights_path`; keep it identical to the training output.
        alt_path = (
            net_cfg["weights_path"] if os.path.isabs(net_cfg["weights_path"]) else os.path.join(_project_root, net_cfg["weights_path"]))
        if os.path.abspath(weights_output_path) != os.path.abspath(alt_path):
            shutil.copy2(weights_output_path, alt_path)
            print(f"[Success] Synchronized copy for execution saved to: {alt_path}")

    now = datetime.now()
    timestamp_folder = now.strftime("training_%Y_%m_%d_%H_%M_%S")
    models_dir = os.path.dirname(weights_output_path) or os.path.join(_project_root, "models")
    archive_dir = os.path.join(models_dir, timestamp_folder)
    os.makedirs(archive_dir, exist_ok=True)

    arch_weights_pioneer = os.path.join(archive_dir, "pioneer_model_weights.json")
    arch_weights_diff = os.path.join(archive_dir, "supervised_w_torch_diff.json")
    arch_history = os.path.join(archive_dir, "training_history.json")

    shutil.copy2(weights_output_path, arch_weights_pioneer)
    shutil.copy2(weights_output_path, arch_weights_diff)
    shutil.copy2(history_output_path, arch_history)

    try:
        from src.visualization.plot_curves import plot_training_history
        plot_training_history(arch_history, output_dir=archive_dir)
        if default_output:
            plot_training_history(history_output_path, output_dir=os.path.join(_project_root, "data", "evaluation"))
        print(f"[Success] Convergence curves generated in: {archive_dir}")
    except Exception as e:
        print(f"[Notice] Plot generation skipped: {e}")

    metadata = {
        "training_id": timestamp_folder,
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": os.path.abspath(dataset_path),
        "total_samples": len(inputs),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": str(train_cfg["optimizer"]).lower(),
        "momentum_if_sgd": float(train_cfg["momentum"]),
        "scheduler": f"CosineAnnealingLR(eta_min={float(train_cfg['scheduler_eta_min'])})" if use_scheduler else "none",
        "param_groups": {
            "hidden_weight": {"lr": float(train_cfg["lr_hidden"]), "weight_decay": float(train_cfg["wd_hidden"])},
            "output_weight": {"lr": float(train_cfg["lr_output"]), "weight_decay": float(train_cfg["wd_output"])},
            **({"hidden_bias": {"lr": float(train_cfg["lr_bias"]), "weight_decay": float(train_cfg["wd_bias"])}} if use_bias else {}),
        },
        "loss": {
            "loss_weight_v": list(train_cfg["loss_weight_v"]),
            "loss_weight_w": list(train_cfg["loss_weight_w"]),
            "loss_near_dock_scale": float(train_cfg["loss_near_dock_scale"]),
            "loss_normalizer": float(train_cfg["loss_normalizer"]),
            "reg_spread": list(train_cfg["reg_spread"]),
            "reg_origin": list(train_cfg["reg_origin"]),
        },
        "beta_reported_loss_only": beta,
        "val_split": float(train_cfg["val_split"]),
        "split": "by group_id (jittered copies stay with their base state)",
        "n_groups": n_groups,
        "n_jittered_rows": len(inputs) - n_groups,
        "seed": int(train_cfg["seed"]),
        "hidden_size": hidden_size,
        "use_bias": use_bias,
        "best_val_loss": result.get("best_val_loss", 0.0),
        "reported_loss_definition": "(MSE_v + beta * MSE_w) / (1 + beta) on normalized targets"
    }
    with open(os.path.join(archive_dir, "training_params.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline Behavioral Cloning Training (PioneerNN)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=None, help="Hidden-layer learning rate (other groups keep their config ratio)")
    parser.add_argument("--momentum", type=float, default=None, help="SGD momentum parameter")
    parser.add_argument("--beta", type=float, default=None, help="Angular weight of the reported Train/Val loss")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset CSV path")
    parser.add_argument("--output", type=str, default=None, help="Destination weights path")
    parser.add_argument("--history", type=str, default=None, help="Destination history path")
    parser.add_argument("--adamw", action="store_true", default=None, help="Use AdamW optimizer")
    parser.add_argument("--sgd", action="store_false", dest="adamw", help="Force pure SGD optimizer")
    parser.add_argument("--bias", action="store_true", default=None, help="Enable layer bias")
    parser.add_argument("--no-bias", action="store_false", dest="bias", help="Disable layer bias")
    args = parser.parse_args()

    train_offline(
        dataset_path=args.dataset,
        weights_output_path=args.output,
        history_output_path=args.history,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        momentum=args.momentum,
        beta=args.beta,
        use_adamw=args.adamw,
        use_bias=args.bias,
    )
