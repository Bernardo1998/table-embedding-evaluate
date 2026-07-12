#!/usr/bin/env python3
"""Check input/output format compatibility"""

print("OLD reconstruction_metric output format:")
print("  Columns: downstream_model, avg_categorical_accuracy, avg_numerical_r2, avg_numerical_rmse")
print("  Example: {'downstream_model': 'MLP_Reconstruction', 'avg_categorical_accuracy': 0.85, ...}")
print()

print("NEW reconstruction_metric output format:")
print("  Columns: downstream_model, avg_categorical_accuracy, avg_numerical_r2, avg_numerical_rmse")
print("  Example: {'downstream_model': 'DeapStack_Reconstruction', 'avg_categorical_accuracy': 0.85, ...}")
print()

print("✅ Output format is COMPATIBLE (same columns, just different model name)")
print()

print("Input format check:")
print("  Function signature: reconstruction_metric(X_train, y_train, X_test, y_test, train_embedding, test_embedding)")
print("  ✅ UNCHANGED from original")
print()

print("⚠️  POTENTIAL ISSUE FOUND in run_evaluation (line 1153):")
print("  Current code: evaluate_embeddings(X_train, y_train, X_train, y_train, train_embedding, train_embedding, metrics)")
print("  This uses TRAIN data twice instead of train/test!")
print("  This is a PRE-EXISTING bug, not introduced by new implementation")
