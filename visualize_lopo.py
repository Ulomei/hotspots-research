"""
Visualise Leave-One-Project-Out (LOPO) AUC results for all three models.

Outputs (inside --out folder, default lopo_plots/):
  lopo_comparison.png  -- grouped bar chart: DE / LR / RF side by side per project
  lopo_de_sorted.png   -- DE LOPO AUC per project, sorted ascending

Usage:
    python visualize_lopo.py
    python visualize_lopo.py --de de_output/de_result.json \
                              --lr logreg_output/logreg_result.json \
                              --rf rf_output/rf_result.json \
                              --out lopo_plots
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DPI = 220
COLORS = {
    "DE":  "#1f77b4",
    "LR":  "#ffd70e",
    "RF":  "#9a2ca0",
}


def load_lopo(json_path):
    with open(json_path) as f:
        data = json.load(f)
    results = data["leave_one_project_out"]["project_results"]
    return {r["project"]: r["auc"] for r in results}


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_comparison(de, lr, rf, out_dir):
    """Grouped horizontal bar chart: all three models, one group per project."""
    projects = sorted(de.keys(), key=lambda p: de.get(p, 0))

    de_vals = [de.get(p, 0) for p in projects]
    lr_vals = [lr.get(p, 0) for p in projects]
    rf_vals = [rf.get(p, 0) for p in projects]

    y = np.arange(len(projects))
    height = 0.26

    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)

    bars_de = ax.barh(y - height, de_vals, height, label="Differential Evolution",
                      color=COLORS["DE"], alpha=0.80, edgecolor="black", linewidth=0.6)
    bars_lr = ax.barh(y,           lr_vals, height, label="Logistic Regression",
                      color=COLORS["LR"], alpha=0.80, edgecolor="black", linewidth=0.6)
    bars_rf = ax.barh(y + height,  rf_vals, height, label="Random Forest",
                      color=COLORS["RF"], alpha=0.80, edgecolor="black", linewidth=0.6)

    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1.0, label="Random baseline (0.50)")

    for bars in (bars_de, bars_lr, bars_rf):
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}", ha="left", va="center", fontsize=6.5,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(projects, fontsize=9)
    ax.set_xlabel("AUC", fontsize=11)
    ax.set_xlim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)

    save(fig, os.path.join(out_dir, "lopo_comparison.png"))


def plot_de_sorted(de, out_dir):
    """DE LOPO AUC per project, sorted ascending."""
    projects_sorted = sorted(de.keys(), key=lambda p: de[p])
    values = [de[p] for p in projects_sorted]

    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)

    bars = ax.barh(projects_sorted, values, color=COLORS["DE"],
                   alpha=0.80, edgecolor="black", linewidth=0.6)

    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1.0, label="Random baseline (0.50)")

    for bar, val in zip(bars, values):
        ax.text(
            val + 0.005, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", ha="left", fontsize=9,
        )

    avg = np.mean(values)
    ax.axvline(avg, color="#e74c3c", linestyle="-.", linewidth=1.2,
               label=f"Mean AUC ({avg:.3f})")

    ax.set_xlabel("AUC", fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)

    save(fig, os.path.join(out_dir, "lopo_de_sorted.png"))


def main():
    parser = argparse.ArgumentParser(
        description="Visualise LOPO AUC results for DE, LR, and RF models."
    )
    parser.add_argument("--de", default="de_output/de_result.json",
                        help="Path to de_result.json")
    parser.add_argument("--lr", default="logreg_output/logreg_result.json",
                        help="Path to logreg_result.json")
    parser.add_argument("--rf", default="rf_output/rf_result.json",
                        help="Path to rf_result.json")
    parser.add_argument("--out", default="lopo_plots",
                        help="Output folder (default: lopo_plots/)")
    args = parser.parse_args()

    for path in (args.de, args.lr, args.rf):
        if not os.path.exists(path):
            print(f"Error: file not found: {path}")
            raise SystemExit(1)

    os.makedirs(args.out, exist_ok=True)

    de = load_lopo(args.de)
    lr = load_lopo(args.lr)
    rf = load_lopo(args.rf)

    common = sorted(set(de) & set(lr) & set(rf))
    print(f"Projects in all three models: {len(common)}")
    de = {p: de[p] for p in common}
    lr = {p: lr[p] for p in common}
    rf = {p: rf[p] for p in common}

    print("Generating comparison chart...")
    plot_comparison(de, lr, rf, args.out)

    print("Generating DE sorted chart...")
    plot_de_sorted(de, args.out)

    print(f"\nDone — 2 files written to {args.out}/")


if __name__ == "__main__":
    main()
