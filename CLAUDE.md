# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a machine learning research codebase for evaluating table embeddings. The main script (`evaluate.py`) implements a comprehensive evaluation framework that assesses the quality of table embeddings using four distinct evaluation methods:

1. **Downstream Performance**: Train ML models on embeddings and evaluate prediction quality
2. **Reconstruction Quality**: Measure how well embeddings can reconstruct original table columns
3. **Clustering Performance**: Evaluate how well embeddings preserve cluster structure
4. **Embedding Quality**: Direct metrics on embedding properties (variance, correlation, entropy)

## Architecture

### Core Evaluation Framework

The evaluation system follows a modular design with a central orchestrator (`evaluate_embeddings`) that runs multiple metric functions in sequence. Each metric function follows a consistent interface:

```python
def metric_function(X_train, y_train, X_test, y_test, train_embedding, test_embedding) -> pd.DataFrame
```

**Key architectural patterns:**
- All metrics return pandas DataFrames for consistent result formatting
- Embeddings can be 2D or 3D (N × l × d); the `reshape_embedding_to_2d()` helper handles both
- Missing values in embeddings are handled with `np.nan_to_num()`
- The system gracefully degrades when embeddings are not provided (uses raw features)

### Metric Functions

1. **`classification_report_metric()`** (evaluate.py:94-301)
   - Tests downstream task performance with Logistic Regression, MLP, and XGBoost
   - Uses GridSearchCV for XGBoost hyperparameter tuning (evaluate.py:169-197)
   - Falls back to RandomForest if XGBoost is unavailable
   - Automatically detects classification vs regression based on target cardinality
   - Uses `SafeLabelEncoder` from utils module to handle unseen categories

2. **`reconstruction_metric()`** (evaluate.py:303-524)
   - Trains separate MLPRegressor for numerical columns and MLPClassifier for categorical columns
   - Uses early stopping when dataset has >20 samples (evaluate.py:356-357)
   - Preprocesses numerical data with SimpleImputer + MinMaxScaler pipeline
   - One-hot encodes categorical columns individually before classification
   - **IMPORTANT**: Currently evaluates on train embeddings (line 401) - this appears to be intentional for testing reconstruction capability

3. **`clustering_metric()`** (evaluate.py:526-643)
   - Uses KMeans clustering (not KNN despite comments)
   - Tests both true K (from target) and sweep values {2, 4, 6, 8}
   - Reports best ARI across all K values for robustness
   - Calculates Adjusted Rand Index (ARI) and silhouette scores

4. **`embedding_quality_metric()`** (evaluate.py:645-825)
   - Computes correlation matrix between dimensions (uses correlation instead of MI for continuous data)
   - Calculates Spearman rank correlation between original and embedding distance matrices
   - Identifies "active dimensions" as those with variance >1% of max variance
   - Discretizes embeddings into 10 bins for entropy calculation

### Dependencies on External Modules

The code imports from a `utils` module that is NOT present in this repository:
- `eval_tables()`: Main evaluation orchestrator function
- `SafeLabelEncoder`: Label encoder that handles unseen categories

**When working with this code:**
- You will need to locate or implement these utilities
- `SafeLabelEncoder` should handle the `transform()` method gracefully when encountering labels not seen during `fit()`
- `eval_tables()` likely handles dataset loading, train/test splitting, and embedding loading

## Running the Code

### Installation

```bash
pip install scikit-learn pandas numpy scipy xgboost
```

### Execution

The main execution block (evaluate.py:864-877) expects:

```bash
python evaluate.py
```

**Required folder structure:**
- Input datasets: `/work/nvme/bdqh/tfm/LTM/data_benchmark/openml_ctr23`
- Embeddings: `/work/nvme/bdqh/tfm/LTM/outputs/embeddings/openml-ctr23`
- Output: `/work/nvme/bdqh/tfm/LTM/outputs/evaluation/openml-ctr23`

**To run with different paths**, modify the paths in the `if __name__ == "__main__"` block.

### Selecting Metrics

To enable/disable specific metrics, edit the `metrics` list in `run_evaluation()` (evaluate.py:841-847):

```python
metrics = [
    ('classification_report', classification_report_metric),
    ('reconstruction', reconstruction_metric),
    ('clustering', clustering_metric),
    ('embedding_quality', embedding_quality_metric),
]
```

Currently only `reconstruction` is enabled by default.

## Important Implementation Details

### Embedding Dimensionality
- The code handles both 2D (N × d) and 3D (N × l × d) embeddings
- 3D embeddings are flattened to 2D as (N × l*d) before being passed to sklearn models
- Use `reshape_embedding_to_2d()` when adding new metric functions

### Model Selection and Hyperparameters
- **XGBoost**: Grid search over n_estimators {50,100,200}, max_depth {3,6,9}, learning_rate {0.01,0.1,0.3}
- **MLP (reconstruction)**: Hidden layers (128, 64), max_iter=10000, early stopping when dataset >20 samples
- **MLP (downstream)**: Hidden layers (100, 50), max_iter=500
- Cross-validation folds are capped at min(5, len(X_train)) to avoid errors on small datasets

### Task Type Detection
Classification vs regression is determined by:
1. If numeric and unique_values/total_values < 0.05 → classification
2. If non-numeric OR unique_values ≤ 10 → classification
3. Otherwise → regression

This heuristic is implemented in `classification_report_metric()` at lines 150-158.

### Known Issues
- Line 369: Debug print statement `print('Xcolumns:\n', X_test.columns)` should be removed
- Reconstruction metric evaluates on train set (line 401) rather than test set
- No utils.py module present - external dependency
