"""Turns a confusion_matrix.csv into confusion_matrix.png in the same style as metrics.save_run's plot:
malignant first (top row and left column), counts in each cell, YlOrRd colours, run-folder name as the title.

Usage:  python cm_to_png.py <run folder>          (reads <run folder>/confusion_matrix.csv, writes the png beside it)
        python cm_to_png.py <path to a csv>       (writes confusion_matrix.png next to that csv)
Or set RUN_PATH below and just run the file.

Accepts both csv layouts: row/column names like "true_Benign" / "pred_Benign" (fusion_e2e / run_fusion), or plain
"Benign" (metrics.save_run). Rows = true, columns = predicted in both."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUN_PATH = "../results/RunsOnFinalSettings/2026-11-13_1152_FUSION_EfficientNetB2_Tune+ComplexMLP-TESTDIFF_FUSION_FROM_LOGITS/Stack__logits____CV_on_val/confusion_matrix.csv"  # used only when no path is given on the command line

BINARY_ORDER = ["Malignant/Pre-Malignant", "Benign"]
RISK_GROUPED_ORDER = ["MEL", "BCC", "AK", "SCC", "NV", "BKL", "DF", "VASC"]


def load_cm(csv_path):
    cm = pd.read_csv(csv_path, index_col=0)
    cm.index = [str(i).removeprefix("true_") for i in cm.index]
    cm.columns = [str(c).removeprefix("pred_") for c in cm.columns]
    for order in (BINARY_ORDER, RISK_GROUPED_ORDER):
        if set(order) == set(cm.index) == set(cm.columns):
            return cm.loc[order, order]
    raise ValueError(f"Unrecognised class names {list(cm.index)} / {list(cm.columns)}; expected {BINARY_ORDER} "
                     f"or {RISK_GROUPED_ORDER}.")


def plot_cm(cm, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm.values, cmap="YlOrRd")
    ax.set_xticks(range(len(cm.columns)))
    ax.set_yticks(range(len(cm.index)))
    ax.set_xticklabels(cm.columns)
    ax.set_yticklabels(cm.index)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm.values[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else RUN_PATH).expanduser()
    csv_path = path if path.suffix == ".csv" else path / "confusion_matrix.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No confusion matrix csv at {csv_path}")
    out_path = csv_path.parent / "confusion_matrix.png"
    cm = load_cm(csv_path)
    print(cm)
    plot_cm(cm, csv_path.parent.resolve().name, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()