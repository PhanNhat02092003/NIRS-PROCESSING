"""Confusion matrices, predicted-vs-reference scatter, and input-gradient
saliency for the trained LensNIR model on DanangLeafy6 -- same analysis
style as the upstream LensNIR paper code (/home/phannhat/LensNIR/scripts/
error_analysis.py, saliency.py, figstyle.py), adapted here for:
  - 6 food classes (not the paper's 3-5) and 6 regression targets (not 1-2)
  - a presence HEAD per substance (aux_multilabel), not a single learned
    quality label or a pure rule-derived one -- the quality confusion
    matrix below is the final derived PASS/FAIL decision (presence head
    gates quality_rules, exactly as deploy_utils.py's production routing
    and additional/LensNIR/train.py's metrics_from_predictions() do), and
    the saliency plot adds one line per substance's presence logit
    alongside the classification and regression lines.
  - real wavelength calibration from leafy-position-scan/{machine}/
    processed/wavelengths.csv instead of the paper code's per-dataset
    linspace approximation (axis_of()).

Outputs, per machine, into additional/DanangLeafy6/figs/{machine}/:
  confusion.png      class confusion (6x6, row-normalised %) + quality
                      confusion (2x2: Vuot nguong / An toan)
  reg_scatter.png     predicted vs reference per substance (6 panels),
                      coloured by true class, log1p-scale axes (heavy-
                      tailed synthetic concentrations)
  saliency.png        |d output / d spectrum| x wavelength SD, per head
                      (class logit of the true class, each of the 6
                      regression targets, each of the 6 presence logits),
                      averaged over test spectra and the 5 outer folds

Usage: python3 plot_error_saliency.py [FLAMENIR OCEANFX]
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_LENSNIR = os.path.join(os.path.dirname(_HERE), "LensNIR")
sys.path.insert(0, _LENSNIR)
from dataset_benchmark import derive_quality, load_benchmark  # noqa: E402
from train import build_model, make_splitter  # noqa: E402

RESULTS_ROOT = Path(_LENSNIR) / "results/main"
FIGS_ROOT = Path(_HERE) / "figs"
N_FOLDS = 5

# Okabe-Ito colour-blind safe palette (same one the upstream paper code uses).
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
          "#56B4E9", "#F0E442", "#000000", "#999999", "#882255"]
LINES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1)),
         (0, (8, 2)), (0, (3, 1, 1, 1)), (0, (2, 2)), "-", "-", "-", "-"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

# Reference absorption bands (nm) to mark on the saliency plot -- same
# chemometrics landmarks discussed earlier this session for these two
# machines' wavelength ranges.
BANDS = {
    "FLAMENIR": [(1200, "C–H"), (1450, "O–H"), (1550, "N–H"), (1700, "C–H")],
    "OCEANFX": [(430, "Chl"), (550, "green"), (670, "Chl"), (725, "red edge")],
}


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False,
        "savefig.dpi": 200,
    })


def pooled(dataset: str):
    keys = ["food_true", "food_pred", "reg_true", "reg_pred", "aux_true", "aux_pred"]
    out = {k: [] for k in keys}
    for f in range(1, N_FOLDS + 1):
        z = np.load(RESULTS_ROOT / dataset / f"fold{f}_test_pred.npz")
        for k in keys:
            out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def cm(t, p, n):
    m = np.zeros((n, n))
    np.add.at(m, (t, p), 1)
    return m


def plot_cm(ax, m, labels, title):
    pct = 100 * m / m.sum(1, keepdims=True).clip(1)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    n = len(labels)
    for i in range(n):
        for j in range(n):
            if m[i, j] > 0:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                        color="white" if pct[i, j] > 55 else "black", fontsize=8)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(labels)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    ax.set_title(title, fontsize=9)


def plot_confusion(machine: str, dataset: str, d: dict, z: dict):
    cls, tnames = d["food_classes"], d["target_names"]
    ft, fp = z["food_true"], z["food_pred"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    plot_cm(axes[0], cm(ft, fp, len(cls)), cls, f"{machine}: phân loại (6 nhóm)")

    q_true = derive_quality(z["reg_true"], ft, cls, tnames, d["quality_rules"], missing_ok=True)
    q_pred = derive_quality(z["reg_pred"], fp, cls, tnames, d["quality_rules"], presence=z["aux_pred"])
    qt, qp = q_true.astype(int), q_pred.astype(int)
    plot_cm(axes[1], cm(qt, qp, 2), ["Vượt ngưỡng", "An toàn"], f"{machine}: chất lượng (suy luận)")
    fig.tight_layout()
    out = FIGS_ROOT / machine / "confusion.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")
    rec_cls = np.diag(cm(ft, fp, len(cls))) / np.bincount(ft, minlength=len(cls))
    rec_q = np.diag(cm(qt, qp, 2)) / np.bincount(qt, minlength=2)
    print(f"  recall phân loại: " + ", ".join(f"{c} {100*r:.1f}%" for c, r in zip(cls, rec_cls)))
    print(f"  recall chất lượng: Vượt ngưỡng {100*rec_q[0]:.1f}%, An toàn {100*rec_q[1]:.1f}%  "
          f"(acc tổng {100*np.mean(qt==qp):.1f}%)")


def plot_scatter(machine: str, d: dict, z: dict):
    cls, tnames = d["food_classes"], d["target_names"]
    ft, fp = z["food_true"], z["food_pred"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes = axes.ravel()
    for j, (t, ax) in enumerate(zip(tnames, axes)):
        yt, yp = z["reg_true"][:, j], z["reg_pred"][:, j]
        mk = ~np.isnan(yt)
        yt_, yp_, ft_ = yt[mk], yp[mk], ft[mk]
        for c in range(len(cls)):
            sel = ft_ == c
            if sel.sum() == 0:
                continue
            ax.scatter(np.log1p(yt_[sel]), np.log1p(yp_[sel]), s=6, color=COLORS[c % len(COLORS)],
                      marker=MARKERS[c % len(MARKERS)], lw=0, alpha=0.6, label=cls[c])
        lim = [0, max(np.log1p(yt_).max(), np.log1p(yp_).max())]
        ax.plot(lim, lim, color="k", lw=0.7, ls="--")
        # MRL threshold lines (per class, where this substance applies)
        thr = sorted({v[1] for r in d["quality_rules"].values() for tt, v in r.items() if tt == t})
        for th in thr:
            ax.axvline(np.log1p(th), color="gray", lw=0.4, ls=":")
        ax.set_xlabel(f"Nồng độ thực tế log1p({t})")
        ax.set_ylabel(f"Nồng độ dự đoán log1p({t})")
        if j == 0:
            ax.legend(fontsize=7, markerscale=1.3, labelspacing=0.2)
    fig.suptitle(f"{machine}: nồng độ dự đoán vs thực tế (gộp 5-fold test)")
    fig.tight_layout()
    out = FIGS_ROOT / machine / "reg_scatter.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def load_wavelengths(machine: str) -> np.ndarray:
    path = f"{os.environ['DATASET_ROOT']}/leafy-position-scan/{machine}/processed/wavelengths.csv"
    return pd.read_csv(path).values[0]


def smooth(v, w):
    if w <= 1:
        return v
    return np.convolve(v, np.ones(w) / w, mode="same")


def plot_saliency(machine: str, dataset: str, d: dict, device):
    X, yf, y_reg = d["X"], d["y_food"], d["y_reg"]
    tnames = d["target_names"]
    heads = ["phân loại"] + list(tnames) + [f"hiện diện[{t}]" for t in tnames]
    n_heads = len(heads)
    acc = np.zeros((n_heads, X.shape[1]))
    rng = np.random.default_rng(0)
    max_test = 2000

    for fold, (_, te) in enumerate(make_splitter(d["groups"]).split(X, yf, d["groups"]), 1):
        z = np.load(RESULTS_ROOT / dataset / f"fold{fold}_test_pred.npz")
        assert np.array_equal(z["food_true"], yf[te]), "test split mismatch for saliency"
        if len(te) > max_test:
            te = rng.choice(te, max_test, replace=False)
        cfg = json.loads((RESULTS_ROOT / dataset / f"fold{fold}_metrics.json").read_text())["config"]
        m = build_model(SimpleNamespace(**cfg))
        m.load_state_dict(torch.load(RESULTS_ROOT / dataset / f"fold{fold}.pt", map_location="cpu",
                                     weights_only=True))
        m.aux_multilabel = True
        m.to(device).eval()
        # OCEANFX's 2136-point spectra: self-attention activations are kept
        # alive for all 13 heads' backward passes (retain_graph=True) on the
        # SAME forward pass, so memory is dominated by seq_len^2, not batch
        # size. The earlier "batch=32 still OOM'd" note was measured while
        # `idx = te[s:s+256]` below ignored this variable and always used a
        # 256-wide slice regardless of `batch` -- now fixed, so a modest
        # batch is safe (batch=1 measured ~839 MiB on a free 15.47 GiB GPU).
        batch = 32 if X.shape[1] > 1000 else 256
        for s in range(0, len(te), batch):
            idx = te[s:s + batch]
            x = torch.tensor(X[idx], device=device, requires_grad=True)
            fl, rz, al = m(x)
            outs = [fl.gather(1, torch.tensor(yf[idx], device=device)[:, None]).squeeze(1)]
            outs += [rz[:, j] for j in range(rz.shape[1])]
            outs += [al[:, j] for j in range(al.shape[1])]
            for h, o in enumerate(outs):
                g, = torch.autograd.grad(o.sum(), x, retain_graph=h < len(outs) - 1)
                acc[h] += (g * m.x_std.reshape(1, -1)).abs().sum(0).detach().cpu().numpy()
            del x, fl, rz, al, g
            if device.type == "cuda":
                torch.cuda.empty_cache()  # release this batch's retained graph before the next one
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()  # the caching allocator otherwise keeps each fold's freed memory reserved

    wl = load_wavelengths(machine)
    order = np.argsort(wl)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    md = [f"## {machine}"]
    for h, name in enumerate(heads):
        v = smooth(acc[h] / acc[h].max(), 3)
        v = v / v.max()
        ax.plot(wl[order], v[order], lw=1.0, color=COLORS[h % len(COLORS)],
               ls=LINES[h % len(LINES)], label=name)
        peaks, used = [], []
        for i in np.argsort(-v):
            if all(abs(wl[i] - u) > 0.05 * (wl.max() - wl.min()) for u in used):
                used.append(wl[i]); peaks.append(f"{wl[i]:.0f} nm ({v[i]:.2f})")
            if len(peaks) == 3:
                break
        md.append(f"{name}: " + ", ".join(peaks))
    ax2 = ax.twinx()
    ax2.plot(wl[order], X.mean(0)[order], color="#9a9a9a", lw=1.6, zorder=0)
    ax2.set_yticks([])
    for b, lab in BANDS[machine]:
        if wl.min() <= b <= wl.max():
            ax.axvline(b, color="k", lw=0.5, ls=":")
            ax.text(b, 1.01, lab, ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=7)
    ax.set_xlim(wl.min(), wl.max())
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Bước sóng (nm)")
    ax.set_ylabel("Độ nhạy (norm.)")
    ax.set_title(f"{machine}: độ nhạy gradient-đầu-vào theo từng head")
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    out = FIGS_ROOT / machine / "saliency.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")
    (FIGS_ROOT / machine / "saliency_peaks.md").write_text("\n".join(md) + "\n")


def run(machine: str):
    dataset = f"DanangLeafy6_{machine}"
    print(f"=== {machine} ===")
    d = load_benchmark(dataset, verbose=False)
    z = pooled(dataset)
    (FIGS_ROOT / machine).mkdir(parents=True, exist_ok=True)
    plot_confusion(machine, dataset, d, z)
    plot_scatter(machine, d, z)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plot_saliency(machine, dataset, d, device)


if __name__ == "__main__":
    setup_style()
    machines = sys.argv[1:] or ["FLAMENIR", "OCEANFX"]
    for m in machines:
        run(m)
