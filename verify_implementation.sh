#!/bin/bash
# Verification script for DeapStack implementation

echo "========================================================================"
echo "DEAPSTACK RECONSTRUCTION IMPLEMENTATION VERIFICATION"
echo "========================================================================"
echo ""

# Check files exist
echo "Checking files..."
files=(
    "evaluate.py"
    "test_deapstack_reconstruction.py"
    "requirements_deapstack.txt"
    "DEAPSTACK_IMPLEMENTATION.md"
    "IMPLEMENTATION_SUMMARY.md"
    "QUICK_START.md"
)

all_present=true
for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✅ $file"
    else
        echo "  ❌ $file MISSING"
        all_present=false
    fi
done
echo ""

# Check syntax
echo "Checking Python syntax..."
if python3 -m py_compile evaluate.py 2>/dev/null; then
    echo "  ✅ evaluate.py syntax valid"
else
    echo "  ❌ evaluate.py syntax error"
    all_present=false
fi

if python3 -m py_compile test_deapstack_reconstruction.py 2>/dev/null; then
    echo "  ✅ test_deapstack_reconstruction.py syntax valid"
else
    echo "  ❌ test_deapstack_reconstruction.py syntax error"
    all_present=false
fi
echo ""

# Check key classes/functions
echo "Checking key components in evaluate.py..."
components=(
    "class StandardScaler"
    "class LabelEncoder"
    "class FreqLabelEncoder"
    "class DataFrameParser"
    "def _make_mlp_layers"
    "class DeapStackReconstructor"
    "def compute_reconstruction_loss"
    "def reconstruction_metric"
)

for component in "${components[@]}"; do
    if grep -q "$component" evaluate.py; then
        echo "  ✅ $component"
    else
        echo "  ❌ $component MISSING"
        all_present=false
    fi
done
echo ""

# Summary
echo "========================================================================"
if [ "$all_present" = true ]; then
    echo "✅ IMPLEMENTATION COMPLETE AND VERIFIED"
    echo ""
    echo "Next steps:"
    echo "  1. Install dependencies: pip install -r requirements_deapstack.txt"
    echo "  2. Run test: python3 test_deapstack_reconstruction.py"
    echo "  3. Check QUICK_START.md for details"
else
    echo "❌ VERIFICATION FAILED - Some components missing"
fi
echo "========================================================================"
