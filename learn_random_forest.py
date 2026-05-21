"""
Random Forest model for method fault prediction.

A complement to learn_risk_weights.py (differential evolution) and
learn_logreg.py (logistic regression). Random Forest is a tree ensemble
that does not require feature normalisation and captures non-linear
relationships between the four metrics.

Feature importances are taken directly from the fitted forest
(mean decrease in Gini impurity across all trees). They are already
non-negative and sum to 1, so no clipping or renormalisation is needed.

Outputs (written to --out folder):
  rf_result.json          -- importances, metrics, CV results
  feature_importance.png  -- bar chart of feature importances
  roc_curve.png           -- ROC curve on the full dataset

Usage:
    python learn_random_forest.py final_output_v15_deduped.csv
    python learn_random_forest.py final_output_v15_deduped.csv --out my_rf
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

FEATURES = ["churn", "complexity", "lines", "coupling"]
CV_FOLDS = 10
RANDOM_STATE = 42
N_ESTIMATORS = 500
MAX_DEPTH = 5
MIN_SAMPLES_LEAF = 20


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    X = df[FEATURES].values
    y = df["is_faulty"].values
    projects = df["project"].values
    return X, y, projects


def find_best_threshold(scores, labels):
    thresholds = np.percentile(scores, np.linspace(0, 100, 200))
    best_f1, best_t = -1.0, np.median(scores)
    for t in thresholds:
        preds = (scores >= t).astype(int)
        score = f1_score(labels, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, t
    return best_t


def precision_at_k(scores, labels, k):
    n = max(1, int(len(scores) * k))
    top_idx = np.argsort(scores)[::-1][:n]
    return labels[top_idx].mean()


def recall_at_k(scores, labels, k):
    n = max(1, int(len(scores) * k))
    top_idx = np.argsort(scores)[::-1][:n]
    total_faulty = labels.sum()
    if total_faulty == 0:
        return 0.0
    return labels[top_idx].sum() / total_faulty


def evaluate(model, X, y, base_rate):
    scores = model.predict_proba(X)[:, 1]
    try:
        auc = roc_auc_score(y, scores)
    except ValueError:
        auc = 0.5
    threshold = find_best_threshold(scores, y)
    preds = (scores >= threshold).astype(int)
    p_at_k = precision_at_k(scores, y, k=base_rate)
    r_at_k = recall_at_k(scores, y, k=base_rate)
    lift = p_at_k / base_rate if base_rate > 0 else 0.0
    return {
        "auc": auc,
        "f1": f1_score(y, preds, zero_division=0),
        "accuracy": accuracy_score(y, preds),
        "precision_at_base_rate": p_at_k,
        "recall_at_base_rate": r_at_k,
        "lift": lift,
        "threshold": threshold,
        "predictions": preds,
        "scores": scores,
    }


def train_model(X, y):
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def cross_validate(X, y, base_rate):
    kf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_results = []

    print(f"Performing {CV_FOLDS}-fold cross-validation...")
    for fold, (train_idx, test_idx) in enumerate(kf.split(X, y)):
        print(f"  Fold {fold + 1}/{CV_FOLDS}...", end="", flush=True)
        model = train_model(X[train_idx], y[train_idx])
        m = evaluate(model, X[test_idx], y[test_idx], base_rate)

        fold_results.append({
            "fold": fold + 1,
            "auc": m["auc"],
            "f1_score": m["f1"],
            "accuracy": m["accuracy"],
            "precision_at_base_rate": m["precision_at_base_rate"],
            "recall_at_base_rate": m["recall_at_base_rate"],
            "lift": m["lift"],
        })
        print(f" AUC={m['auc']:.4f}  "
              f"P@{base_rate:.1%}={m['precision_at_base_rate']:.4f}  "
              f"Lift={m['lift']:.2f}x")

    return fold_results


def cross_validate_lopo(X, y, projects, base_rate):
    unique_projects = sorted(set(projects))
    lopo_results = []

    print(f"\nPerforming Leave-One-Project-Out CV ({len(unique_projects)} projects)...")
    for project in unique_projects:
        test_mask = projects == project
        y_test = y[test_mask]

        if len(set(y_test)) < 2:
            print(f"  {project:<22}: skipped (test set has only one class)")
            continue

        print(f"  {project:<22}...", end="", flush=True)
        model = train_model(X[~test_mask], y[~test_mask])
        m = evaluate(model, X[test_mask], y_test, base_rate)

        lopo_results.append({
            "project": project,
            "n_test": int(test_mask.sum()),
            "n_faulty_test": int(y_test.sum()),
            "auc": m["auc"],
            "f1_score": m["f1"],
            "accuracy": m["accuracy"],
            "precision_at_base_rate": m["precision_at_base_rate"],
            "recall_at_base_rate": m["recall_at_base_rate"],
            "lift": m["lift"],
        })
        print(f" AUC={m['auc']:.4f}  P@{base_rate:.1%}={m['precision_at_base_rate']:.4f}  "
              f"Lift={m['lift']:.2f}x  (n={test_mask.sum()}, faulty={y_test.sum()})")

    return lopo_results


def plot_feature_importance(importances, out_dir):
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(FEATURES, importances, color=colors, alpha=0.75,
                  edgecolor="black", linewidth=1.5)
    for bar, val in zip(bars, importances):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean decrease in Gini impurity", fontsize=12)
    ax.set_title(
        f"Random Forest — Feature Importance\n"
        f"({N_ESTIMATORS} trees, mean decrease in Gini impurity)",
        fontsize=12,
    )
    ax.set_ylim(0, max(importances) * 1.3)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "feature_importance.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_roc(scores, labels, base_rate, out_dir):
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2.2,
            label=f"Random Forest (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC = 0.50)")
    ax.axvline(base_rate, color="gray", linestyle=":", linewidth=1.2,
               label=f"Base rate ({base_rate:.1%})")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Random Forest", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "roc_curve.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Random Forest model for method fault prediction."
    )
    parser.add_argument("input_csv", help="CSV from extract_bugsinpy_methods.py")
    parser.add_argument(
        "--out", default="rf_output",
        help="Output folder (default: rf_output/)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f"Error: file not found: {args.input_csv}")
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    X, y, projects = load_data(args.input_csv)
    base_rate = y.mean()
    n_faulty = int((y == 1).sum())
    n_total = len(y)

    print(f"Loaded {n_total} methods  ({n_faulty} faulty, {n_total - n_faulty} non-faulty)")
    print(f"Fault base rate: {base_rate:.1%}  |  Projects: {len(set(projects))}\n")

    fold_results = cross_validate(X, y, base_rate)

    avg = lambda rs, key: float(np.mean([r[key] for r in rs]))
    print(f"\nStratified K-Fold averages ({CV_FOLDS} folds):")
    print(f"  AUC={avg(fold_results,'auc'):.4f}  F1={avg(fold_results,'f1_score'):.4f}  "
          f"Acc={avg(fold_results,'accuracy'):.4f}  "
          f"P@K={avg(fold_results,'precision_at_base_rate'):.4f}  "
          f"Lift={avg(fold_results,'lift'):.2f}x")

    lopo_results = cross_validate_lopo(X, y, projects, base_rate)

    if lopo_results:
        print(f"\nLOPO averages ({len(lopo_results)} projects evaluated):")
        print(f"  AUC={avg(lopo_results,'auc'):.4f}  F1={avg(lopo_results,'f1_score'):.4f}  "
              f"Acc={avg(lopo_results,'accuracy'):.4f}  "
              f"P@K={avg(lopo_results,'precision_at_base_rate'):.4f}  "
              f"Lift={avg(lopo_results,'lift'):.2f}x")

    print("\nTraining final model on full dataset...")
    model = train_model(X, y)
    final = evaluate(model, X, y, base_rate)

    importances = model.feature_importances_
    tn, fp, fn, tp = confusion_matrix(y, final["predictions"]).ravel()

    k_label = f"{base_rate:.1%}"
    print(f"\n{'='*70}")
    print("FINAL MODEL")
    print(f"{'='*70}")
    print(f"\nFeature importances (mean decrease in Gini impurity):")
    for name, imp in zip(FEATURES, importances):
        print(f"  {name:<12}: {imp:.4f}")
    print(f"\nAUC:                    {final['auc']:.4f}")
    print(f"F1 Score:               {final['f1']:.4f}")
    print(f"Accuracy:               {final['accuracy']:.4f}")
    print(f"Base rate (fault rate): {base_rate:.1%}")
    print(f"Precision@{k_label}:        {final['precision_at_base_rate']:.4f}"
          f"  (fraction of top-{k_label} that are truly faulty)")
    print(f"Recall@{k_label}:           {final['recall_at_base_rate']:.4f}"
          f"  (fraction of all faulty found in top-{k_label})")
    print(f"Lift:                   {final['lift']:.2f}x")
    print(f"\nConfusion Matrix (threshold={final['threshold']:.4f}):")
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    result = {
        "model": "random_forest",
        "hyperparameters": {
            "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH,
            "min_samples_leaf": MIN_SAMPLES_LEAF,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        },
        "feature_importances": {name: float(imp) for name, imp in zip(FEATURES, importances)},
        "normalized_weights": {name: float(imp) for name, imp in zip(FEATURES, importances)},
        "metrics": {
            "auc": float(final["auc"]),
            "f1_score": float(final["f1"]),
            "accuracy": float(final["accuracy"]),
            "base_rate": float(base_rate),
            "precision_at_base_rate": float(final["precision_at_base_rate"]),
            "recall_at_base_rate": float(final["recall_at_base_rate"]),
            "lift": float(final["lift"]),
        },
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "cross_validation": {
            "folds": CV_FOLDS,
            "fold_results": fold_results,
            "averages": {
                "auc": avg(fold_results, "auc"),
                "f1_score": avg(fold_results, "f1_score"),
                "accuracy": avg(fold_results, "accuracy"),
                "precision_at_base_rate": avg(fold_results, "precision_at_base_rate"),
                "recall_at_base_rate": avg(fold_results, "recall_at_base_rate"),
                "lift": avg(fold_results, "lift"),
            },
        },
        "leave_one_project_out": {
            "projects_evaluated": len(lopo_results),
            "project_results": lopo_results,
            "averages": {
                "auc": avg(lopo_results, "auc"),
                "f1_score": avg(lopo_results, "f1_score"),
                "accuracy": avg(lopo_results, "accuracy"),
                "precision_at_base_rate": avg(lopo_results, "precision_at_base_rate"),
                "recall_at_base_rate": avg(lopo_results, "recall_at_base_rate"),
                "lift": avg(lopo_results, "lift"),
            } if lopo_results else {},
        },
    }

    json_path = os.path.join(args.out, "rf_result.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {json_path}")

    print("\nGenerating plots...")
    plot_feature_importance(importances, args.out)
    plot_roc(final["scores"], y, base_rate, args.out)

    print(f"\nAll outputs saved to: {os.path.abspath(args.out)}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
