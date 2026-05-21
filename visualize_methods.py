"""
Visualize faulty vs non-faulty method data from BugsInPy extraction results.

Each plot is saved as a separate high-resolution file inside a 'plots/' folder.

Outputs (inside plots/):
  dist_<feature>.png   — KDE + histogram for that feature (raw | normalized)
  box_<feature>.png    — Box plot for that feature (raw | normalized)
  pairplot.png         — Scatter matrix of all feature pairs (normalized)
  pca2d.png            — 2D PCA projection with feature loading arrows

Usage:
    python visualize_methods.py final_output_v14.csv
    python visualize_methods.py final_output_v14.csv --out my_plots
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURES = ["churn", "complexity", "lines", "coupling"]
COLORS = {1: "#e74c3c", 0: "#27ae60"}  # red / green
DPI = 220
RNG_SEED = 42


def load(csv_path):
    df = pd.read_csv(csv_path)
    df_norm = df.copy()
    for f in FEATURES:
        mn, mx = df[f].min(), df[f].max()
        df_norm[f] = (df[f] - mn) / (mx - mn + 1e-9)
    return df, df_norm


def legend_handles():
    return [
        mpatches.Patch(color=COLORS[1], label="Faulty"),
        mpatches.Patch(color=COLORS[0], label="Non-faulty"),
    ]


def kde_curve(values, n_points=400):
    if len(values) < 2 or values.std() == 0:
        return np.array([]), np.array([])
    kde = gaussian_kde(values, bw_method="scott")
    xs = np.linspace(values.min(), values.max(), n_points)
    return xs, kde(xs)


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Distributions ────────────────────────────────────────────────────────────
def plot_distributions(df, df_norm, out_dir):
    """One file per feature: left = raw, right = normalized."""
    rng = np.random.default_rng(RNG_SEED)

    for feature in FEATURES:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

        for ax, (data, suffix) in zip(axes, [(df, "Raw"), (df_norm, "Normalized")]):
            for is_faulty in [0, 1]:
                mask = df["is_faulty"] == is_faulty
                vals = data.loc[mask, feature].values
                color = COLORS[is_faulty]

                ax.hist(vals, bins=40, density=True,
                        color=color, alpha=0.22, edgecolor="none")

                xs, ys = kde_curve(vals)
                if len(xs):
                    ax.plot(xs, ys, color=color, linewidth=2.2)
                    ax.fill_between(xs, ys, alpha=0.14, color=color)

                ax.axvline(vals.mean(), color=color, linewidth=1.5,
                           linestyle="--", alpha=0.9)

            ax.set_title(suffix, fontsize=11)
            ax.set_xlabel(feature, fontsize=10)
            ax.set_ylabel("Density", fontsize=10)
            ax.grid(True, alpha=0.3)

        fig.legend(handles=legend_handles(), loc="lower center", ncol=2,
                   fontsize=11, bbox_to_anchor=(0.5, -0.04))
        save(fig, os.path.join(out_dir, f"dist_{feature}.png"))


# ─── Box plots ────────────────────────────────────────────────────────────────
def plot_boxplots(df, df_norm, out_dir):
    """
    One file per feature per scale: box_raw_<feature>.png and box_norm_<feature>.png.
    Y-axis is clipped at the 97th percentile so the box body is clearly visible
    even when a few extreme outliers exist. Outlier count is annotated.
    """
    for feature in FEATURES:
        for data, suffix, tag in [(df, "Raw", "raw"), (df_norm, "Normalized", "norm")]:
            fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)

            groups = [
                data.loc[df["is_faulty"] == 0, feature].values,
                data.loc[df["is_faulty"] == 1, feature].values,
            ]

            bp = ax.boxplot(
                groups,
                labels=["Non-faulty", "Faulty"],
                patch_artist=True,
                medianprops=dict(color="black", linewidth=2.2),
                flierprops=dict(marker="o", markersize=3, alpha=0.3,
                                markeredgewidth=0),
                widths=0.5,
            )
            for box, is_faulty in zip(bp["boxes"], [0, 1]):
                box.set_facecolor(COLORS[is_faulty])
                box.set_alpha(0.6)

            all_vals = np.concatenate(groups)
            clip_top = np.percentile(all_vals, 97)
            ax.set_ylim(bottom=0, top=clip_top * 1.05)

            clipped = int((all_vals > clip_top).sum())
            if clipped:
                ax.text(0.98, 0.98, f"{clipped} point(s) above clip",
                        transform=ax.transAxes, fontsize=8, color="gray",
                        ha="right", va="top")

            ax.set_ylabel(feature, fontsize=10)
            ax.grid(True, axis="y", alpha=0.3)

            save(fig, os.path.join(out_dir, f"box_{tag}_{feature}.png"))


# ─── Pair scatter matrix ──────────────────────────────────────────────────────
def plot_pairplot(df_norm, out_dir):
    """Single file: scatter for every pair of features (normalized)."""
    n = len(FEATURES)
    fig, axes = plt.subplots(n, n, figsize=(15, 14), constrained_layout=True)

    for row, f_y in enumerate(FEATURES):
        for col, f_x in enumerate(FEATURES):
            ax = axes[row][col]

            if row == col:
                for is_faulty in [0, 1]:
                    vals = df_norm.loc[df_norm["is_faulty"] == is_faulty, f_x].values
                    xs, ys = kde_curve(vals)
                    if len(xs):
                        ax.plot(xs, ys, color=COLORS[is_faulty], linewidth=2)
                        ax.fill_between(xs, ys, alpha=0.2, color=COLORS[is_faulty])
                ax.set_yticks([])
            else:
                for is_faulty in [0, 1]:
                    mask = df_norm["is_faulty"] == is_faulty
                    ax.scatter(
                        df_norm.loc[mask, f_x],
                        df_norm.loc[mask, f_y],
                        c=COLORS[is_faulty], alpha=0.18, s=7,
                        linewidths=0, rasterized=True,
                    )

            if row == n - 1:
                ax.set_xlabel(f_x, fontsize=9)
            if col == 0:
                ax.set_ylabel(f_y, fontsize=9)

            ax.grid(True, alpha=0.2)

    fig.legend(handles=legend_handles(), loc="lower center", ncol=2,
               fontsize=11, bbox_to_anchor=(0.5, -0.01))
    save(fig, os.path.join(out_dir, "pairplot.png"))


# ─── 2D PCA ──────────────────────────────────────────────────────────────────
def plot_pca(df, out_dir):
    """Single file: 2D PCA projection with feature loading arrows."""
    X = df[FEATURES].values
    y = df["is_faulty"].values

    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=RNG_SEED)
    X_pca = pca.fit_transform(X_scaled)

    var1, var2 = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)

    for is_faulty in [0, 1]:
        mask = y == is_faulty
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=COLORS[is_faulty], alpha=0.35, s=15,
            linewidths=0, rasterized=True,
        )

    loadings = pca.components_.T
    scale = np.abs(X_pca).max() * 0.45
    for i, feature in enumerate(FEATURES):
        dx, dy = loadings[i, 0] * scale, loadings[i, 1] * scale
        ax.annotate("", xy=(dx, dy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="navy", lw=2))
        ax.text(dx * 1.16, dy * 1.16, feature,
                fontsize=10, color="navy", fontweight="bold",
                ha="center", va="center")

    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_xlabel(f"PC1  ({var1:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC2  ({var2:.1f}% variance)", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(handles=legend_handles(), fontsize=10)

    save(fig, os.path.join(out_dir, "pca2d.png"))


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Visualize faulty vs non-faulty method distributions."
    )
    parser.add_argument("csv", help="CSV produced by extract_bugsinpy_methods.py")
    parser.add_argument("--out", default="plots",
                        help="Output folder (default: plots/)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df, df_norm = load(args.csv)
    faulty = (df["is_faulty"] == 1).sum()
    non_faulty = (df["is_faulty"] == 0).sum()
    print(f"Loaded {len(df)} methods — {faulty} faulty, {non_faulty} non-faulty")
    print(f"Output folder: {os.path.abspath(args.out)}\n")

    print("Distributions...")
    plot_distributions(df, df_norm, args.out)

    print("Box plots...")
    plot_boxplots(df, df_norm, args.out)

    print("Pair plot...")
    plot_pairplot(df_norm, args.out)

    print("PCA...")
    plot_pca(df, args.out)

    print(f"\nDone — {4*len(FEATURES) + 2} files written to {args.out}/")


if __name__ == "__main__":
    main()
