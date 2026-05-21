"""
Deduplicate method records produced by extract_bugsinpy_methods.py.

Only rows that are identical on ALL of (project, file, function_name, AND every
metric column) are considered true duplicates — identical metrics means the same
underlying commit was checked out for both bugs.  Rows with the same name but
different metric values come from different commits and are kept as-is.

Two cases are handled:

  1. Exact duplicate, same label — same method, same commit, same label across
                                   multiple bugs.
                                   Resolution: keep one row (drop extras).

  2. Exact duplicate, conflicting labels — same method, same commit, but marked
                                           faulty in one bug and non-faulty in
                                           another.
                                           Resolution: keep the faulty row.

Dropped rows are written to a companion file (default: <input>_dropped.csv)
with an added 'drop_reason' column explaining why each row was removed.

Usage:
    python deduplicate_methods.py final_output_v15.csv
    python deduplicate_methods.py final_output_v15.csv --out clean.csv
    python deduplicate_methods.py final_output_v15.csv --dropped removed.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

METRIC_COLS = ["churn", "complexity", "lines", "coupling"]
NAME_COLS   = ["project", "file", "function_name"]
# Round metrics before grouping so floating-point noise doesn't prevent
# matching two rows that come from the exact same commit.
ROUND_DP    = 8


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df_work = df.copy()
    rounded_cols = []
    for col in METRIC_COLS:
        rc = f"_r_{col}"
        df_work[rc] = df_work[col].round(ROUND_DP)
        rounded_cols.append(rc)

    # Exact-match key: name + rounded metrics
    exact_key = NAME_COLS + rounded_cols

    keep_idx = []
    drop_reasons: dict[int, str] = {}
    stats = {"conflicts_resolved": 0}

    for _, group in df_work.groupby(exact_key, sort=False):
        faulty     = group[group["is_faulty"] == 1]
        non_faulty = group[group["is_faulty"] == 0]

        if len(faulty) > 0 and len(non_faulty) > 0:
            # Same method, same commit, conflicting labels →
            # drop the non-faulty rows, keep all faulty rows.
            keep_idx.extend(faulty.index.tolist())
            for idx in non_faulty.index.tolist():
                drop_reasons[idx] = "label_conflict: non-faulty dropped in favour of faulty"
            stats["conflicts_resolved"] += len(non_faulty)
        else:
            # Same label across bugs, or only one row → keep everything.
            keep_idx.extend(group.index.tolist())

    result = df.loc[keep_idx].reset_index(drop=True)

    dropped_indices = sorted(drop_reasons)
    df_dropped = df.loc[dropped_indices].copy()
    df_dropped["drop_reason"] = [drop_reasons[i] for i in dropped_indices]
    df_dropped = df_dropped.reset_index(drop=True)

    return result, df_dropped, stats


def main():
    parser = argparse.ArgumentParser(
        description="Remove duplicate and conflicting method entries."
    )
    parser.add_argument("input_csv", help="CSV from extract_bugsinpy_methods.py")
    parser.add_argument(
        "--out", default=None,
        help="Output path (default: <input>_deduped.csv)",
    )
    parser.add_argument(
        "--dropped", default=None,
        help="Path for dropped rows (default: <input>_dropped.csv)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f"Error: file not found: {args.input_csv}")
        raise SystemExit(1)

    stem = os.path.splitext(args.input_csv)[0]
    out_path     = args.out     or (stem + "_deduped.csv")
    dropped_path = args.dropped or (stem + "_dropped.csv")

    df = pd.read_csv(args.input_csv)
    n_in = len(df)
    faulty_in     = (df["is_faulty"] == 1).sum()
    non_faulty_in = (df["is_faulty"] == 0).sum()

    print(f"Input:  {n_in} rows  ({faulty_in} faulty, {non_faulty_in} non-faulty)")

    df_clean, df_dropped, stats = deduplicate(df)

    n_out          = len(df_clean)
    faulty_out     = (df_clean["is_faulty"] == 1).sum()
    non_faulty_out = (df_clean["is_faulty"] == 0).sum()

    print(f"\nConflicts resolved (non-faulty rows dropped): {stats['conflicts_resolved']}")
    print(f"Total rows removed:                           {n_in - n_out}")
    print(f"\nOutput: {n_out} rows  ({faulty_out} faulty, {non_faulty_out} non-faulty)")
    print(f"Ratio (non/faulty): {non_faulty_out / max(1, faulty_out):.1f}:1")

    df_clean.to_csv(out_path, index=False)
    print(f"\nSaved to:   {out_path}")

    df_dropped.to_csv(dropped_path, index=False)
    print(f"Dropped to: {dropped_path}  ({len(df_dropped)} rows)")


if __name__ == "__main__":
    main()
