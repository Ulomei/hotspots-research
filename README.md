# hotspots-research

Research code and data for the [hotspots](https://github.com/Ulomei/hotspots) defect prediction tool. This repository contains the full pipeline used to collect the training dataset from [BugsInPy](https://github.com/soarsmu/BugsInPy), train and evaluate three models, and select the final weights used in the tool.

## Repository contents

| File / folder | Purpose |
|---|---|
| `extract_bugsinpy_methods_v2.py` | Clones every BugsInPy project, checks out each buggy commit, and extracts per-method features and fault labels |
| `deduplicate_methods.py` | Removes duplicate records that arise when the same method appears in multiple bugs |
| `learn_risk_weights.py` | Trains the Differential Evolution weighted-sum model and saves results to `de_output/` |
| `learn_logreg.py` | Trains the Logistic Regression model and saves results to `logreg_output/` |
| `learn_random_forest.py` | Trains the Random Forest model and saves results to `rf_output/` |
| `visualize_lopo.py` | Generates per-project LOPO AUC bar charts saved to `lopo_plots/` |
| `visualize_methods.py` | Generates feature distribution box plots saved to `plots/` |
| `output_v2_deduped.csv` | The deduplicated dataset used for all model training (6 195 methods, 20.1% faulty) |
| `de_output/de_result.json` | DE model results: weights, AUC, Lift, cross-validation and LOPO scores |
| `logreg_output/logreg_result.json` | Logistic regression results |
| `rf_output/rf_result.json` | Random forest results |

## Dataset

6 195 methods extracted from 16 open-source Python projects in BugsInPy. Each row contains four features — code churn, cyclomatic complexity, lines of code, coupling — and a binary fault label (1 = faulty, 0 = non-faulty). 1 246 methods (20.1%) are faulty.

## Reproducing the results

Install dependencies:

```bash
pip install pandas numpy scipy scikit-learn gitpython lizard tree-sitter tree-sitter-python
```

Run the scripts in order:

```bash
# 1. Collect data (requires internet access, clones ~16 repos)
python extract_bugsinpy_methods_v2.py /path/to/BugsInPy/projects output_v2.csv

# 2. Deduplicate
python deduplicate_methods.py output_v2.csv --out output_v2_deduped.csv

# 3. Train models
python learn_risk_weights.py output_v2_deduped.csv --out de_output
python learn_logreg.py output_v2_deduped.csv --out logreg_output
python learn_random_forest.py output_v2_deduped.csv --out rf_output

# 4. Generate plots
python visualize_lopo.py --de de_output/de_result.json --lr logreg_output/logreg_result.json --rf rf_output/rf_result.json --out lopo_plots
python visualize_methods.py output_v2_deduped.csv --out plots
```

Steps 1 and 2 can be skipped — use the provided `output_v2_deduped.csv` directly as input to the training scripts.

## Results summary

Evaluated using stratified 10-fold CV and Leave-One-Project-Out (LOPO) cross-validation:

| Model | LOPO AUC | LOPO Lift | 10-fold AUC |
|---|---|---|---|
| Differential Evolution | **0.699** | **1.96** | 0.653 |
| Logistic Regression | 0.689 | 1.85 | 0.650 |
| Random Forest | 0.686 | 1.95 | 0.669 |

Differential Evolution was selected for the tool based on its best LOPO generalisation and directly interpretable weights: churn = 0.572, complexity = 0.167, lines = 0.183, coupling = 0.080.
