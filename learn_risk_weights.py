"""
Learn optimal weights for the risk calculation formula from labeled data.

This pipeline reads a CSV with faulty/non-faulty methods and their metrics
(churn, complexity, lines, coupling), then learns weights that best separate
faulty from non-faulty methods using differential evolution.

Optimization target: AUC (threshold-free ranking metric that matches how
hotspots.py is actually used — users inspect the top-N ranked functions, so
ranking quality matters more than binary classification at a fixed threshold).

Normalisation is fitted on the training fold only and applied to the test fold,
avoiding data leakage.

Outputs (written to --out folder):
  de_result.json            -- weights, metrics, CV results
  feature_weights.png       -- bar chart of normalised weights
  learning_convergence.png  -- AUC over DE iterations (full-dataset run)
  roc_curve.png             -- ROC curve on the full dataset

Usage:
    python learn_risk_weights.py <input_csv>
    python learn_risk_weights.py <input_csv> --out my_results --method minimize
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold

FEATURES = ['churn', 'complexity', 'lines', 'coupling']
CV_FOLDS = 10
RANDOM_STATE = 42


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    features = df[FEATURES].values
    labels = df['is_faulty'].values
    projects = df['project'].values
    return features, labels, projects


def normalize_features(X_train, X_test=None):
    """Min-max normalise using only training-set statistics."""
    feat_min = X_train.min(axis=0)
    feat_max = X_train.max(axis=0)
    feat_range = feat_max - feat_min
    feat_range[feat_range == 0] = 1e-9
    X_train_n = (X_train - feat_min) / feat_range
    if X_test is not None:
        X_test_n = (X_test - feat_min) / feat_range
        return X_train_n, X_test_n, feat_min, feat_max
    return X_train_n, feat_min, feat_max


def compute_risk_score(features_normalized, weights):
    return features_normalized @ weights


def find_best_threshold(risk_scores, labels):
    thresholds = np.percentile(risk_scores, np.linspace(0, 100, 200))
    best_f1, best_t = -1.0, np.median(risk_scores)
    for t in thresholds:
        preds = (risk_scores >= t).astype(int)
        score = f1_score(labels, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, t
    return best_t


def precision_at_k(risk_scores, labels, k):
    n = max(1, int(len(risk_scores) * k))
    top_idx = np.argsort(risk_scores)[::-1][:n]
    return labels[top_idx].mean()


def recall_at_k(risk_scores, labels, k):
    n = max(1, int(len(risk_scores) * k))
    top_idx = np.argsort(risk_scores)[::-1][:n]
    total_faulty = labels.sum()
    if total_faulty == 0:
        return 0.0
    return labels[top_idx].sum() / total_faulty


def evaluate_weights(weights, X_n, labels, base_rate):
    risk_scores = compute_risk_score(X_n, weights)
    try:
        auc = roc_auc_score(labels, risk_scores)
    except ValueError:
        auc = 0.5
    threshold = find_best_threshold(risk_scores, labels)
    predictions = (risk_scores >= threshold).astype(int)
    p_at_k = precision_at_k(risk_scores, labels, k=base_rate)
    r_at_k = recall_at_k(risk_scores, labels, k=base_rate)
    lift = p_at_k / base_rate if base_rate > 0 else 0.0
    return {
        'auc': auc,
        'f1': f1_score(labels, predictions, zero_division=0),
        'accuracy': accuracy_score(labels, predictions),
        'precision_at_base_rate': p_at_k,
        'recall_at_base_rate': r_at_k,
        'lift': lift,
        'predictions': predictions,
        'threshold': threshold,
        'risk_scores': risk_scores,
    }


def objective_function(weights, X_n, labels):
    risk_scores = compute_risk_score(X_n, weights)
    try:
        return -roc_auc_score(labels, risk_scores)
    except ValueError:
        return 0.0


def learn_weights_single_fold(X_n, labels, method='differential_evolution'):
    bounds = [(0, 5)] * 4
    history = []

    initial_weights = np.array([1.0, 1.0, 1.0, 1.0])
    history.append({
        'weights': initial_weights.copy(),
        'auc': -objective_function(initial_weights, X_n, labels),
    })

    if method == 'differential_evolution':
        def callback(xk, _=None):
            auc = -objective_function(xk, X_n, labels)
            history.append({'weights': xk.copy(), 'auc': auc})
            if len(history) % 10 == 0:
                nw = xk / (xk.sum() + 1e-9)
                print(f"    iter {len(history):3d}: AUC={auc:.4f}  "
                      f"churn={nw[0]:.3f} complexity={nw[1]:.3f} "
                      f"lines={nw[2]:.3f} coupling={nw[3]:.3f}")

        result = differential_evolution(
            objective_function,
            bounds,
            args=(X_n, labels),
            seed=RANDOM_STATE,
            maxiter=300,
            popsize=15,
            callback=callback,
            workers=1,
        )
    else:
        def callback(xk):
            history.append({
                'weights': xk.copy(),
                'auc': -objective_function(xk, X_n, labels),
            })

        result = minimize(
            objective_function,
            initial_weights,
            args=(X_n, labels),
            method='L-BFGS-B',
            bounds=bounds,
            callback=callback,
            options={'maxiter': 1000, 'ftol': 1e-6},
        )

    best_weights = result.x
    best_auc = -objective_function(best_weights, X_n, labels)
    return best_weights, best_auc, history


def cross_validate(features, labels, method, base_rate):
    kf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = []

    print(f"Performing {CV_FOLDS}-fold cross-validation...")
    for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels)):
        print(f"  Fold {fold + 1}/{CV_FOLDS}...", end="", flush=True)

        X_train_n, X_test_n, _, _ = normalize_features(
            features[train_idx], features[test_idx]
        )
        fold_weights, _, _ = learn_weights_single_fold(X_train_n, labels[train_idx], method)
        m = evaluate_weights(fold_weights, X_test_n, labels[test_idx], base_rate)

        cv_results.append({
            'fold': fold + 1,
            'weights': fold_weights.tolist(),
            'auc': m['auc'],
            'f1_score': m['f1'],
            'accuracy': m['accuracy'],
            'precision_at_base_rate': m['precision_at_base_rate'],
            'recall_at_base_rate': m['recall_at_base_rate'],
            'lift': m['lift'],
        })
        print(f" AUC={m['auc']:.4f}  "
              f"P@{base_rate:.1%}={m['precision_at_base_rate']:.4f}  "
              f"Lift={m['lift']:.2f}x")

    return cv_results


def cross_validate_lopo(features, labels, projects, method, base_rate):
    unique_projects = sorted(set(projects))
    lopo_results = []

    print(f"\nPerforming Leave-One-Project-Out CV ({len(unique_projects)} projects)...")
    if method == 'differential_evolution':
        print("  Note: each project runs a full DE optimisation — this will take a while.")
    for project in unique_projects:
        test_mask = projects == project
        y_test = labels[test_mask]

        if len(set(y_test)) < 2:
            print(f"  {project:<22}: skipped (test set has only one class)")
            continue

        print(f"  {project:<22}...", end="", flush=True)
        X_train_n, X_test_n, _, _ = normalize_features(
            features[~test_mask], features[test_mask]
        )
        fold_weights, _, _ = learn_weights_single_fold(X_train_n, labels[~test_mask], method)
        m = evaluate_weights(fold_weights, X_test_n, y_test, base_rate)

        lopo_results.append({
            'project': project,
            'n_test': int(test_mask.sum()),
            'n_faulty_test': int(y_test.sum()),
            'auc': m['auc'],
            'f1_score': m['f1'],
            'accuracy': m['accuracy'],
            'precision_at_base_rate': m['precision_at_base_rate'],
            'recall_at_base_rate': m['recall_at_base_rate'],
            'lift': m['lift'],
        })
        print(f" AUC={m['auc']:.4f}  P@{base_rate:.1%}={m['precision_at_base_rate']:.4f}  "
              f"Lift={m['lift']:.2f}x  (n={test_mask.sum()}, faulty={y_test.sum()})")

    return lopo_results


def plot_convergence(history, out_dir):
    auc_scores = [h['auc'] for h in history]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(auc_scores, linewidth=2, color='#1f77b4')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('AUC', fontsize=12)
    ax.set_title('AUC Convergence During Differential Evolution', fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, 'learning_convergence.png')
    fig.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_feature_weights(norm_weights, out_dir):
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(FEATURES, norm_weights, color=colors, alpha=0.75,
                  edgecolor='black', linewidth=1.5)
    for bar, w in zip(bars, norm_weights):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{w:.3f}', ha='center', va='bottom',
                fontsize=11, fontweight='bold')
    ax.set_ylabel('Normalised weight', fontsize=12)
    ax.set_title('Differential Evolution — Learned Feature Weights\n(normalised to sum to 1)', fontsize=12)
    ax.set_ylim(0, max(norm_weights) * 1.3)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, 'feature_weights.png')
    fig.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_roc(risk_scores, labels, base_rate, out_dir):
    fpr, tpr, _ = roc_curve(labels, risk_scores)
    auc = roc_auc_score(labels, risk_scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='#1f77b4', linewidth=2.2,
            label=f'Differential Evolution (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.50)')
    ax.axvline(base_rate, color='gray', linestyle=':', linewidth=1.2,
               label=f'Base rate ({base_rate:.1%})')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve — Differential Evolution', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, 'roc_curve.png')
    fig.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Learn optimal risk weights from labeled method data."
    )
    parser.add_argument("input_csv", help="CSV from extract_bugsinpy_methods.py")
    parser.add_argument(
        "--out", default="de_output",
        help="Output folder (default: de_output/)",
    )
    parser.add_argument(
        "--method", default="differential_evolution",
        choices=["differential_evolution", "minimize"],
        help="Optimization method",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f"Error: file not found: {args.input_csv}")
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    features, labels, projects = load_data(args.input_csv)
    base_rate = labels.mean()
    n_faulty = int((labels == 1).sum())
    n_total = len(labels)

    print(f"Loaded {n_total} methods  ({n_faulty} faulty, {n_total - n_faulty} non-faulty)")
    print(f"Fault base rate: {base_rate:.1%}  |  Projects: {len(set(projects))}\n")

    cv_results = cross_validate(features, labels, args.method, base_rate)

    avg = lambda rs, key: float(np.mean([r[key] for r in rs]))
    print(f"\nStratified K-Fold averages ({CV_FOLDS} folds):")
    print(f"  AUC={avg(cv_results,'auc'):.4f}  F1={avg(cv_results,'f1_score'):.4f}  "
          f"Acc={avg(cv_results,'accuracy'):.4f}  "
          f"P@K={avg(cv_results,'precision_at_base_rate'):.4f}  "
          f"Lift={avg(cv_results,'lift'):.2f}x")

    lopo_results = cross_validate_lopo(features, labels, projects, args.method, base_rate)

    if lopo_results:
        print(f"\nLOPO averages ({len(lopo_results)} projects evaluated):")
        print(f"  AUC={avg(lopo_results,'auc'):.4f}  F1={avg(lopo_results,'f1_score'):.4f}  "
              f"Acc={avg(lopo_results,'accuracy'):.4f}  "
              f"P@K={avg(lopo_results,'precision_at_base_rate'):.4f}  "
              f"Lift={avg(lopo_results,'lift'):.2f}x")

    print("\nLearning final weights on full dataset...")
    X_n, feat_min, feat_max = normalize_features(features)
    best_weights, _, history = learn_weights_single_fold(X_n, labels, args.method)

    norm_weights = best_weights / (best_weights.sum() + 1e-9)
    final = evaluate_weights(best_weights, X_n, labels, base_rate)
    tn, fp, fn, tp = confusion_matrix(labels, final['predictions']).ravel()

    k_label = f"{base_rate:.1%}"
    print(f"\n{'='*70}")
    print("FINAL MODEL")
    print(f"{'='*70}")
    print(f"\nRaw weights:              Normalised weights:")
    for name, rw, nw in zip(FEATURES, best_weights, norm_weights):
        print(f"  {name:<12}: {rw:.6f}        {nw:.4f}")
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
        'model': 'differential_evolution',
        'raw_weights': {name: float(w) for name, w in zip(FEATURES, best_weights)},
        'normalized_weights': {name: float(w) for name, w in zip(FEATURES, norm_weights)},
        'normalization': {
            'feat_min': feat_min.tolist(),
            'feat_max': feat_max.tolist(),
        },
        'metrics': {
            'auc': float(final['auc']),
            'f1_score': float(final['f1']),
            'accuracy': float(final['accuracy']),
            'base_rate': float(base_rate),
            'precision_at_base_rate': float(final['precision_at_base_rate']),
            'recall_at_base_rate': float(final['recall_at_base_rate']),
            'lift': float(final['lift']),
        },
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        },
        'cross_validation': {
            'folds': CV_FOLDS,
            'fold_results': cv_results,
            'averages': {
                'auc': avg(cv_results, 'auc'),
                'f1_score': avg(cv_results, 'f1_score'),
                'accuracy': avg(cv_results, 'accuracy'),
                'precision_at_base_rate': avg(cv_results, 'precision_at_base_rate'),
                'recall_at_base_rate': avg(cv_results, 'recall_at_base_rate'),
                'lift': avg(cv_results, 'lift'),
            },
        },
        'leave_one_project_out': {
            'projects_evaluated': len(lopo_results),
            'project_results': lopo_results,
            'averages': {
                'auc': avg(lopo_results, 'auc'),
                'f1_score': avg(lopo_results, 'f1_score'),
                'accuracy': avg(lopo_results, 'accuracy'),
                'precision_at_base_rate': avg(lopo_results, 'precision_at_base_rate'),
                'recall_at_base_rate': avg(lopo_results, 'recall_at_base_rate'),
                'lift': avg(lopo_results, 'lift'),
            } if lopo_results else {},
        },
    }

    json_path = os.path.join(args.out, 'de_result.json')
    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {json_path}")

    print("\nGenerating plots...")
    plot_convergence(history, args.out)
    plot_feature_weights(norm_weights, args.out)
    plot_roc(final['risk_scores'], labels, base_rate, args.out)

    print(f"\nAll outputs saved to: {os.path.abspath(args.out)}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
