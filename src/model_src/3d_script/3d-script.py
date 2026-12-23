#!/usr/bin/env python3
"""
Strict 3D counterpart of the supplied partial-residual 10-slice pipeline.
Input .npy: (3,H,W,Z), typically (3,275,275,270), or (H,W,Z,3).
Channel order: PRE, POST, MASK. Internally converted to (3,Z,H,W).
No per-slice encoding/fusion: Conv3d processes the complete volume.
Same encoder stages, partial residuals, GroupNorm, 128-hidden-unit MLP,
AdamW, Duke CV/checkpoint/threshold logic, and external ensemble workflow.
Preprocessing must already normalize PRE/POST to [0,1].
--target_z 0 preserves native depth; a positive value center-pads/crops Z.
Batch size >1 requires matching resulting depths within each batch.
CSV columns are unchanged: path_padded, patient_id, binary_label, and
fold_id for Duke (bpe_grade/split can remain in the master CSVs).
"""
from contextlib import nullcontext
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve
USE_BF16 = True
def precision_context(device):
    """BF16 autocast on supported CUDA; FP32-only variants use no autocast."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if USE_BF16 else nullcontext()
# ----------------------------
# Utils
# ----------------------------
def seed_everything(seed: int = 1337):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
def safe_makedirs(p: Path):
    p.mkdir(parents=True, exist_ok=True)
def ensure_3zhw(x: np.ndarray) -> np.ndarray:
    """Convert (3,H,W,Z) or (H,W,Z,3) to contiguous float32 (3,Z,H,W)."""
    if x.ndim != 4:
        raise ValueError(f"Expected (3,H,W,Z) or (H,W,Z,3), got {x.shape}")
    if x.shape[0] == 3:
        out = np.transpose(x, (0, 3, 1, 2))
    elif x.shape[-1] == 3:
        out = np.transpose(x, (3, 2, 0, 1))
    else:
        raise ValueError(f"Expected 3 channels [pre,post,mask], got {x.shape}")
    if min(out.shape[1:]) < 1:
        raise ValueError(f"Empty spatial dimension: {x.shape}")
    return np.ascontiguousarray(out, dtype=np.float32)
# ----------------------------
# Paired intensity augmentation
# ----------------------------
@dataclass
class AugParams:
    aug_prob: float
    gamma_min: float
    gamma_max: float
    contrast_min: float
    contrast_max: float
    brightness_delta: float
    noise_std: float
    blur_prob: float
    blur_sigma_min: float
    blur_sigma_max: float
    intensity_scale_min: float
    intensity_scale_max: float
def _gaussian_blur_czhw(x_czhw: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian, same sigma for both intensity channels/all axes."""
    if sigma <= 0:
        return x_czhw
    C = x_czhw.shape[0]
    k = max(3, int(6 * sigma) | 1)
    grid = torch.arange(k, device=x_czhw.device, dtype=x_czhw.dtype) - k // 2
    kernel = torch.exp(-(grid ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    x = x_czhw.unsqueeze(0)
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[axis + 2] = k
        padding = [0, 0, 0]
        padding[axis] = k // 2
        weight = kernel.view(*shape).repeat(C, 1, 1, 1, 1)
        x = F.conv3d(x, weight, padding=tuple(padding), groups=C)
    return x.squeeze(0)
class PairedIntensityAugment:
    """
    Applies ONE set of random intensity transforms per sample, and applies it:
      - with shared transform parameters across the entire PRE/POST volumes
      - never to mask channels
    """
    def __init__(self, p: AugParams):
        self.p = p
    def __call__(self, x_czhw: torch.Tensor) -> torch.Tensor:
        """
        x_czhw: (C=3, Z, H, W) where C=[pre,post,mask], values in [0,1]
        returns: same shape, still in [0,1], mask kept binary
        """
        if torch.rand(1).item() > self.p.aug_prob:
            return x_czhw
        x = x_czhw.clone()
        # Extract PRE and POST volumes; preserve the mask channel.
        prepost = x[0:2]
        # --- Sample ONE set of params (applied to ALL intensity maps) ---
        scale = torch.empty(1).uniform_(self.p.intensity_scale_min, self.p.intensity_scale_max).item()
        delta = (
            torch.empty(1).uniform_(-self.p.brightness_delta, self.p.brightness_delta).item()
            if self.p.brightness_delta > 0 else 0.0
        )
        c = torch.empty(1).uniform_(self.p.contrast_min, self.p.contrast_max).item()
        g = torch.empty(1).uniform_(self.p.gamma_min, self.p.gamma_max).item()
        do_blur = (torch.rand(1).item() < self.p.blur_prob)
        sigma = (
            torch.empty(1).uniform_(self.p.blur_sigma_min, self.p.blur_sigma_max).item()
            if do_blur else 0.0
        )
        prepost = prepost * scale
        prepost = prepost + delta
        mean = prepost.mean()
        prepost = (prepost - mean) * c + mean
        prepost = torch.clamp(prepost, 0.0, 1.0)
        prepost = prepost.pow(g)
        if self.p.noise_std > 0:
            prepost = prepost + torch.randn_like(prepost) * self.p.noise_std
        if do_blur and sigma > 0:
            prepost = _gaussian_blur_czhw(prepost, sigma=sigma)
        prepost = torch.clamp(prepost, 0.0, 1.0)
        x[0:2] = prepost
        x[2:3] = (x[2:3] > 0.5).float()
        return x
# ----------------------------
# Dataset
# ----------------------------
class BpeNPYDataset(torch.utils.data.Dataset):
    """
    Loads a 3-channel volume -> returns (C=3, Z, H, W), y as float.
    Assumes intensities already normalized to [0,1] per patient.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        target_hw: Tuple[int, int] = (275, 275),
        augment: Optional[PairedIntensityAugment] = None,
        target_z: int = 0
    ):
        self.df = df.reset_index(drop=True)
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))
        self.augment = augment
        self.target_z = int(target_z)
        if self.target_z < 0:
            raise ValueError("target_z must be >= 0")
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = str(row["path_padded"])
        y = int(row["binary_label"])
        pid = str(row.get("patient_id", ""))
        x_czhw = torch.from_numpy(ensure_3zhw(np.load(path)))
        # Preserve native Z during the original H/W safety-resize operation.
        if tuple(x_czhw.shape[2:]) != self.target_hw:
            size = (x_czhw.shape[1], *self.target_hw)
            x_czhw = F.interpolate(x_czhw.unsqueeze(0), size=size,
                                   mode="trilinear", align_corners=False).squeeze(0)
        # Optional explicit center pad/crop; default never changes depth.
        if self.target_z > 0:
            depth = x_czhw.shape[1]
            if depth > self.target_z:
                start = (depth - self.target_z) // 2
                x_czhw = x_czhw[:, start:start + self.target_z]
            elif depth < self.target_z:
                gap = self.target_z - depth
                x_czhw = F.pad(x_czhw, (0, 0, 0, 0, gap // 2, gap - gap // 2))
        x_czhw[2:3] = (x_czhw[2:3] > 0.5).float()
        if self.augment is not None:
            x_czhw = self.augment(x_czhw)
        return {
            "x": x_czhw,  # (C=3,Z,H,W)
            "y": torch.tensor(y, dtype=torch.float32),
            "patient_id": pid,
            "path_padded": path,
        }
# ----------------------------
# Model: full-volume 3D encoder + MLP
# ----------------------------
class ConvGNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.gn = nn.GroupNorm(num_groups=g, num_channels=out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.gn(self.conv(x)))
class PreActResidualGNBlock(nn.Module):
    """
    Pre-activation residual block with a clean identity shortcut:
        x -------------------------------> (+) -> y
         -> GN -> ReLU -> Conv -> GN -> ReLU -> Conv ->
    Because the residual branch preserves shape/channels, the shortcut is exactly x.
    During backpropagation this gives an identity contribution to the block Jacobian:
        dy/dx = I + dF/dx
    which helps gradients reach earlier encoder layers.
    """
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.gn1 = nn.GroupNorm(num_groups=g, num_channels=channels)
        self.act1 = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups=g, num_channels=channels)
        self.act2 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.gn1(x)
        out = self.act1(out)
        out = self.conv1(out)
        out = self.gn2(out)
        out = self.act2(out)
        out = self.conv2(out)
        # Residual addition: y = x + F(x)
        return identity + out
class VolumeEncoder(nn.Module):
    """
    Encodes the full (pre,post,mask) volume into a feature vector.
    Includes a 1x1x1 mixer in front and pre-activation residual blocks at each
    fixed-resolution stage to improve gradient flow through the deep encoder.
    """
    def __init__(self, in_ch: int = 3, base_ch: int = 32, gn_groups: int = 8, dropout: float = 0.0, stem_stride: int = 2):
        super().__init__()
        self.mixer = nn.Conv3d(in_ch, in_ch, kernel_size=1, bias=False)
        self.stem = ConvGNBlock(in_ch, base_ch, groups=gn_groups, s=stem_stride)
        # Same depth/capacity pattern as before, but each two-convolution stage now
        # has an identity shortcut instead of being a pure sequential chain.
        self.b1 = PreActResidualGNBlock(base_ch, groups=gn_groups)
        # Downsampling changes spatial size/channel count, so keep it outside the
        # identity residual block for this controlled experiment.
        self.down1 = ConvGNBlock(base_ch, base_ch * 2, groups=gn_groups, s=2)
        self.b2 = PreActResidualGNBlock(base_ch * 2, groups=gn_groups)
        self.down2 = ConvGNBlock(base_ch * 2, base_ch * 4, groups=gn_groups, s=2)
        self.b3 = PreActResidualGNBlock(base_ch * 4, groups=gn_groups)
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_dim = base_ch * 4
    def forward(self, x_bczhw: torch.Tensor) -> torch.Tensor:
        x = self.mixer(x_bczhw)
        x = self.stem(x)
        x = self.b1(x)
        x = self.down1(x)
        x = self.b2(x)
        x = self.down2(x)
        x = self.b3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return x
class Bpe3DNet(nn.Module):
    """Input (B,3,Z,H,W); one 3D volume feature vector feeds the same MLP."""
    def __init__(self, base_ch: int = 32, gn_groups: int = 8, enc_dropout: float = 0.0,
                 head_dropout: float = 0.25, hidden_dim: int = 128, stem_stride: int = 2):
        super().__init__()
        self.encoder = VolumeEncoder(in_ch=3, base_ch=base_ch, gn_groups=gn_groups, dropout=enc_dropout, stem_stride=stem_stride)
        d = self.encoder.out_dim
        self.head = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.head(features).squeeze(1)
# ----------------------------
# Metrics / threshold sweep
# ----------------------------
@torch.no_grad()
def run_inference(model: nn.Module, loader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    model.eval()
    probs = []
    ys = []
    pids = []
    paths = []
    for batch in loader:
        x = batch["x"].to(device)  # (B,3,Z,H,W)
        y = batch["y"].cpu().numpy().astype(np.int32)
        with precision_context(device):
            logits = model(x)
        p = torch.sigmoid(logits.float()).detach().cpu().numpy()
        probs.append(p)
        ys.append(y)
        pids.extend(batch["patient_id"])
        paths.extend(batch["path_padded"])
    probs = np.concatenate(probs, axis=0)
    ys = np.concatenate(ys, axis=0)
    return probs, ys, pids, paths
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    out = {}
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["auprc"] = float("nan")
    return out
def bootstrap_ci(y_true, y_prob, n_boot=1000, seed=1337):
    rng = np.random.RandomState(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)  # sample with replacement
        y_t = y_true[idx]
        y_p = y_prob[idx]
        # skip bad samples (only one class)
        if len(np.unique(y_t)) < 2:
            continue
        try:
            score = roc_auc_score(y_t, y_p)
            scores.append(score)
        except:
            continue
    if len(scores) == 0:
        return np.nan, np.nan
    lower = np.percentile(scores, 2.5)
    upper = np.percentile(scores, 97.5)
    return float(lower), float(upper)
def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)
    best_idx = int(np.nanargmax(f1s)) if len(f1s) else 0
    best_t = float(thresholds[best_idx]) if len(thresholds) else 0.5
    best_f1 = float(f1s[best_idx]) if len(f1s) else float("nan")
    return best_t, best_f1
# ----------------------------
# Training
# ----------------------------
def train_one_fold(
    fold_id: int,
    duke_df: pd.DataFrame,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device
) -> Dict:
    safe_makedirs(out_dir)
    train_df = duke_df[duke_df["fold_id"] != fold_id].copy()
    val_df = duke_df[duke_df["fold_id"] == fold_id].copy()
    aug = PairedIntensityAugment(AugParams(
        aug_prob=args.aug_prob,
        gamma_min=args.gamma_min, gamma_max=args.gamma_max,
        contrast_min=args.contrast_min, contrast_max=args.contrast_max,
        brightness_delta=args.brightness_delta,
        noise_std=args.noise_std,
        blur_prob=args.blur_prob, blur_sigma_min=args.blur_sigma_min, blur_sigma_max=args.blur_sigma_max,
        intensity_scale_min=args.intensity_scale_min, intensity_scale_max=args.intensity_scale_max
    )) if args.aug_prob > 0 else None
    train_ds = BpeNPYDataset(train_df, target_hw=(args.target_hw, args.target_hw), target_z=args.target_z, augment=aug)
    val_ds   = BpeNPYDataset(val_df,   target_hw=(args.target_hw, args.target_hw), target_z=args.target_z, augment=None)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    model = Bpe3DNet(
        base_ch=args.base_ch,
        gn_groups=args.gn_groups,
        enc_dropout=args.enc_dropout,
        head_dropout=args.head_dropout,
        hidden_dim=args.hidden_dim, stem_stride=args.stem_stride
    ).to(device)
    pos_weight = torch.tensor([args.pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_auroc = -1.0
    best_epoch = -1
    best_ckpt_path = out_dir / "best_auroc.ckpt"
    no_improve = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)  # (B,3,Z,H,W)
            y = batch["y"].to(device)  # (B,)
            optimizer.zero_grad(set_to_none=True)
            with precision_context(device):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        y_prob, y_true, _, _ = run_inference(model, val_loader, device)
        m = compute_metrics(y_true, y_prob)
        auroc = m["auroc"]
        avg_loss = float(np.mean(losses)) if losses else float("nan")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        row = {"epoch": epoch, "train_loss": avg_loss, "val_auroc": auroc, "val_auprc": m["auprc"], "sec": elapsed}
        row.update(peak_allocated_gib=peak_gib, precision=args.precision, stem_stride=getattr(args, "stem_stride", 1))
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)
        print(f"[fold {fold_id}] epoch peak allocated VRAM={peak_gib:.2f} GiB", flush=True)
        print(f"[fold {fold_id}] epoch {epoch:03d} loss={avg_loss:.4f} val_AUROC={auroc:.4f} val_AUPRC={m['auprc']:.4f} ({elapsed:.1f}s)")
        improved = (not np.isnan(auroc)) and (auroc > best_auroc + 1e-6)
        if improved:
            best_auroc = float(auroc)
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args),
                "fold_id": fold_id,
                "best_epoch": best_epoch,
                "best_auroc": best_auroc,
            }, best_ckpt_path)
        else:
            no_improve += 1
        # Patience still counts from the first epoch; stopping waits for the minimum.
        if epoch >= args.min_epochs and no_improve >= args.patience:
            print(f"[fold {fold_id}] Early stop at epoch {epoch} (no AUROC improve for {args.patience}). Best epoch={best_epoch}, AUROC={best_auroc:.4f}")
            break
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    y_prob, y_true, pids, paths = run_inference(model, val_loader, device)
    t_best, f1_best = best_f1_threshold(y_true, y_prob)
    y_pred = (y_prob >= t_best).astype(np.int32)
    val_out = pd.DataFrame({
        "path_padded": paths,
        "patient_id": pids,
        "y_true": y_true.astype(int),
        "y_prob": y_prob.astype(float),
        "y_pred": y_pred.astype(int),
        "fold_id": fold_id,
        "threshold_best_f1": t_best,
    })
    val_out.to_csv(out_dir / "duke_val_preds.csv", index=False)
    metrics = compute_metrics(y_true, y_prob)
    metrics.update({
        "fold_id": fold_id,
        "best_epoch_auroc": best_epoch,
        "best_auroc_during_training": best_auroc,
        "threshold_best_f1": t_best,
        "best_f1_on_val": f1_best,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "target_hw": int(args.target_hw),
        "target_z": int(args.target_z),
    })
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)
    return metrics
# ----------------------------
# Main orchestration
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duke_csv", type=str, required=True)
    ap.add_argument("--ispy_csv", type=str, required=True)
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--stem_stride", type=int, choices=[1, 2, 3], default=2)
    ap.add_argument("--target_hw", type=int, default=275)
    ap.add_argument("--target_z", type=int, default=0,
                    help="0 preserves native Z; positive values center-pad/crop to this depth")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=50)
    ap.add_argument("--min_epochs", type=int, default=0,
                    help="Do not early stop before completing this many epochs")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--pos_weight", type=float, default=1.5)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--gn_groups", type=int, default=8)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--enc_dropout", type=float, default=0.0)
    ap.add_argument("--head_dropout", type=float, default=0.25)
    ap.add_argument("--aug_prob", type=float, default=0.9)
    ap.add_argument("--gamma_min", type=float, default=0.7)
    ap.add_argument("--gamma_max", type=float, default=1.5)
    ap.add_argument("--contrast_min", type=float, default=0.8)
    ap.add_argument("--contrast_max", type=float, default=1.2)
    ap.add_argument("--brightness_delta", type=float, default=0.05)
    ap.add_argument("--noise_std", type=float, default=0.02)
    ap.add_argument("--blur_prob", type=float, default=0.10)
    ap.add_argument("--blur_sigma_min", type=float, default=0.3)
    ap.add_argument("--blur_sigma_max", type=float, default=1.0)
    ap.add_argument("--intensity_scale_min", type=float, default=0.8)
    ap.add_argument("--intensity_scale_max", type=float, default=1.2)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--folds", type=str, default="1,2,3,4,5")
    args = ap.parse_args()
    if args.target_z < 0 or args.target_hw < 1 or args.batch_size < 1:
        ap.error("Require target_z >= 0, target_hw >= 1, and batch_size >= 1")
    if args.max_epochs < 1 or not 0 <= args.min_epochs <= args.max_epochs or args.patience < 1:
        ap.error("Require max_epochs >= 1, 0 <= min_epochs <= max_epochs, and patience >= 1")

    seed_everything(args.seed)
    device = torch.device(args.device if (torch.cuda.is_available() and args.device != "cpu") else "cpu")
    if USE_BF16:
        if device.type != "cuda":
            raise RuntimeError("This BF16 variant requires a BF16-capable CUDA GPU (such as A100).")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Selected CUDA GPU does not support BF16.")
    args.precision = "bf16-mixed" if USE_BF16 else "float32"
    print(f"Precision={args.precision} | stem_stride={getattr(args, 'stem_stride', 1)}", flush=True)
    run_dir = Path(args.run_dir)
    safe_makedirs(run_dir)
    duke_df = pd.read_csv(args.duke_csv)
    ispy_df = pd.read_csv(args.ispy_csv)
    if "fold_id" in duke_df.columns:
        duke_df["fold_id"] = duke_df["fold_id"].astype(int)
    duke_df["binary_label"] = duke_df["binary_label"].astype(int)
    ispy_df["binary_label"] = ispy_df["binary_label"].astype(int)
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    fold_metrics = []
    fold_thresholds = []
    fold_ckpts = []
    for fold_id in folds:
        print(f"\n===== TRAIN FOLD {fold_id} =====")
        out_dir = run_dir / f"fold_{fold_id}"
        m = train_one_fold(fold_id, duke_df, out_dir, args, device)
        fold_metrics.append(m)
        fold_thresholds.append(float(m["threshold_best_f1"]))
        fold_ckpts.append(str(out_dir / "best_auroc.ckpt"))
    cv_summary = {
        "folds": folds,
        "fold_ckpts": fold_ckpts,
        "fold_thresholds": fold_thresholds,
        "mean_threshold": float(np.mean(fold_thresholds)) if fold_thresholds else 0.5,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
    }
    with open(run_dir / "cv_summary.json", "w") as f:
        json.dump(cv_summary, f, indent=2)
    pd.DataFrame(fold_metrics).to_csv(run_dir / "cv_metrics.csv", index=False)
    print("\n===== EXTERNAL ISPY INFERENCE (PER FOLD) =====")
    ext_dir = run_dir / "ispy_external"
    safe_makedirs(ext_dir)
    ispy_preds = []
    for fold_id in folds:
        ds = BpeNPYDataset(ispy_df, target_hw=(args.target_hw, args.target_hw), target_z=args.target_z, augment=None)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, drop_last=False
        )
        model = Bpe3DNet(
            base_ch=args.base_ch,
            gn_groups=args.gn_groups,
            enc_dropout=args.enc_dropout,
            head_dropout=args.head_dropout,
            hidden_dim=args.hidden_dim, stem_stride=args.stem_stride
        ).to(device)
        ckpt_path = run_dir / f"fold_{fold_id}" / "best_auroc.ckpt"
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        y_prob, y_true, pids, paths = run_inference(model, loader, device)
        df_out = pd.DataFrame({
            "path_padded": paths,
            "patient_id": pids,
            "y_true": y_true.astype(int),
            f"y_prob_fold{fold_id}": y_prob.astype(float),
        })
        out_csv = ext_dir / f"ispy_fold_{fold_id}_preds.csv"
        df_out.to_csv(out_csv, index=False)
        ispy_preds.append(df_out)
    merged = ispy_preds[0]
    for dfp in ispy_preds[1:]:
        merged = merged.merge(dfp, on=["path_padded", "patient_id", "y_true"], how="inner")
    prob_cols = [c for c in merged.columns if c.startswith("y_prob_fold")]
    merged["y_prob_ens"] = merged[prob_cols].mean(axis=1)
    t_ens = float(np.mean(fold_thresholds)) if fold_thresholds else 0.5
    merged["threshold_ens"] = t_ens
    merged["y_pred_ens"] = (merged["y_prob_ens"].values >= t_ens).astype(int)
    y_true = merged["y_true"].values.astype(int)
    y_prob = merged["y_prob_ens"].values.astype(float)
    ext_metrics = compute_metrics(y_true, y_prob)
    ci_low, ci_high = bootstrap_ci(y_true, y_prob)
    ext_metrics["auroc_ci_low"] = ci_low
    ext_metrics["auroc_ci_high"] = ci_high
    print(f"External AUROC: {ext_metrics['auroc']:.4f} "
      f"(95% CI: {ci_low:.4f} - {ci_high:.4f})")
    ext_metrics["threshold_ens"] = t_ens
    try:
        ext_metrics["f1_at_threshold_ens"] = float(f1_score(y_true, (y_prob >= t_ens).astype(int)))
    except Exception:
        ext_metrics["f1_at_threshold_ens"] = float("nan")
    merged.to_csv(ext_dir / "ispy_ensemble_preds.csv", index=False)
    with open(ext_dir / "ispy_external_metrics.json", "w") as f:
        json.dump(ext_metrics, f, indent=2)
    print("\n===== DONE =====")
    print("CV summary:", run_dir / "cv_summary.json")
    print("ISPY ensemble preds:", ext_dir / "ispy_ensemble_preds.csv")
    print("ISPY external metrics:", ext_dir / "ispy_external_metrics.json")
if __name__ == "__main__":
    main()
