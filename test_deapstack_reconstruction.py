"""Test script for DeapStack reconstruction with toy dataset."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import sys
sys.path.append('.')
from evaluate import reconstruction_metric

# Set random seed
np.random.seed(42)
n_samples = 500

print("Generating toy dataset...")
# Generate toy dataset with mixed types
df = pd.DataFrame({
    # Binary columns
    'binary_1': np.random.choice([0, 1], n_samples),
    'binary_2': np.random.choice(['Yes', 'No'], n_samples),

    # Categorical columns
    'cat_low': np.random.choice(['A', 'B', 'C'], n_samples),
    'cat_med': np.random.choice(list('ABCDEFGH'), n_samples),

    # Numerical columns
    'num_1': np.random.randn(n_samples) * 10 + 50,
    'num_2': np.random.uniform(0, 100, n_samples),
    'num_3': np.random.exponential(5, n_samples),

    # Target
    'target': np.random.choice([0, 1, 2], n_samples)
})

# Split data
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# Generate synthetic embeddings with structure
# (embeddings should correlate with features for learnable reconstruction)
embedding_dim = 32
train_embedding = np.random.randn(len(X_train), embedding_dim) * 0.5
test_embedding = np.random.randn(len(X_test), embedding_dim) * 0.5

# Add structure: make embeddings correlate with numerical features
print("Adding structure to embeddings...")
numeric_cols = X_train.select_dtypes(include=[np.number]).columns
for i in range(min(embedding_dim // 3, len(numeric_cols))):
    col_idx = i % len(numeric_cols)
    col_values_train = X_train[numeric_cols[col_idx]].values
    col_values_test = X_test[numeric_cols[col_idx]].values

    # Normalize to [-1, 1] range
    col_min = col_values_train.min()
    col_max = col_values_train.max()
    col_range = col_max - col_min
    if col_range > 0:
        normalized_train = 2 * (col_values_train - col_min) / col_range - 1
        normalized_test = 2 * (col_values_test - col_min) / col_range - 1

        train_embedding[:, i] = normalized_train + np.random.randn(len(X_train)) * 0.3
        test_embedding[:, i] = normalized_test + np.random.randn(len(X_test)) * 0.3

# Run reconstruction
print("\n" + "="*70)
print("RUNNING DEAPSTACK RECONSTRUCTION")
print("="*70 + "\n")

results = reconstruction_metric(X_train, y_train, X_test, y_test,
                                train_embedding, test_embedding)

# Display results
print("\n" + "="*70)
print("RECONSTRUCTION RESULTS")
print("="*70)
print(results.to_string(index=False))
print("\n" + "-"*70)
print("SUMMARY:")
print(f"  Categorical Accuracy: {results['avg_categorical_accuracy'].values[0]:.3f}")
print(f"  Numerical R²:         {results['avg_numerical_r2'].values[0]:.3f}")
print(f"  Numerical RMSE:       {results['avg_numerical_rmse'].values[0]:.3f}")
print(f"  Categorical Columns:  {int(results['num_categorical_columns'].values[0])}")
print(f"  Numerical Columns:    {int(results['num_numerical_columns'].values[0])}")
print("="*70)
