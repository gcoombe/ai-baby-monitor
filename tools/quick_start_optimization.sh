#!/bin/bash

# Quick Start Script for Threshold Optimization
# This script walks you through the optimization process

set -e

echo "=================================="
echo "Baby Monitor Threshold Optimization"
echo "=================================="
echo ""

# Check if annotations directory exists
if [ ! -d "annotations" ]; then
    echo "Creating annotations directory..."
    mkdir -p annotations
fi

# Check if there are any annotations
ANNOTATION_COUNT=$(ls -1 annotations/*.json 2>/dev/null | wc -l)

if [ $ANNOTATION_COUNT -eq 0 ]; then
    echo "⚠️  No annotations found in annotations/ directory"
    echo ""
    echo "To get started, you need to annotate your videos with ground truth labels."
    echo ""
    echo "Options:"
    echo "  1. Use an external tool (CVAT, Label Studio) and import annotations"
    echo "  2. Create annotations manually using our JSON format"
    echo ""
    echo "See tools/THRESHOLD_OPTIMIZATION_README.md for detailed instructions"
    echo ""

    read -p "Would you like to create an example annotation? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Creating example annotation..."
        cp tools/example_annotation.json annotations/example.json
        echo "✓ Example created at annotations/example.json"
        echo ""
        echo "Edit this file to match your video, then run this script again."
    fi
    exit 0
fi

echo "Found $ANNOTATION_COUNT annotation file(s)"
echo ""

# Ask what to do
echo "What would you like to do?"
echo "  1. Test single video with current thresholds"
echo "  2. Run full optimization (grid search)"
echo "  3. Run quick optimization (random search, 100 configs)"
echo "  4. Visualize previous results"
echo ""
read -p "Enter choice (1-4): " CHOICE

case $CHOICE in
    1)
        echo ""
        echo "Testing single configuration..."
        echo ""

        # Get first annotation file
        FIRST_ANNOTATION=$(ls annotations/*.json | head -1)
        VIDEO_PATH=$(python3 -c "import json; print(json.load(open('$FIRST_ANNOTATION'))['video_path'])")

        echo "Video: $VIDEO_PATH"
        echo "Annotation: $FIRST_ANNOTATION"
        echo ""

        python3 tools/threshold_evaluator.py \
            "$VIDEO_PATH" \
            "$FIRST_ANNOTATION" \
            --motion-threshold 25 \
            --motion-min-area 500 \
            --awake-confirmation 30.0 \
            --sleep-confirmation 300.0
        ;;

    2)
        echo ""
        echo "Running full grid search optimization..."
        echo "This may take a while depending on your parameter space."
        echo ""

        python3 tools/optimize_thresholds.py \
            annotations/ \
            --output optimization_results.json \
            --optimized-config config_optimized.yaml \
            --config config.yaml \
            --metric overall

        echo ""
        echo "✓ Optimization complete!"
        echo "Results saved to: optimization_results.json"
        echo "Optimized config: config_optimized.yaml"
        echo ""
        echo "Review the results, then apply with:"
        echo "  cp config_optimized.yaml config.yaml"
        ;;

    3)
        echo ""
        echo "Running quick random search optimization (100 configurations)..."
        echo ""

        python3 tools/optimize_thresholds.py \
            annotations/ \
            --output optimization_results.json \
            --optimized-config config_optimized.yaml \
            --config config.yaml \
            --random-search \
            --max-combinations 100 \
            --metric overall

        echo ""
        echo "✓ Optimization complete!"
        echo "Results saved to: optimization_results.json"
        echo "Optimized config: config_optimized.yaml"
        ;;

    4)
        echo ""
        if [ ! -f "optimization_results.json" ]; then
            echo "❌ No results file found (optimization_results.json)"
            echo "Run optimization first (option 2 or 3)"
            exit 1
        fi

        echo "Generating visualizations..."
        mkdir -p plots

        python3 tools/visualize_results.py \
            optimization_results.json \
            --output-dir plots

        echo ""
        echo "✓ Plots saved to plots/ directory"
        echo ""
        echo "Generated plots:"
        ls -1 plots/*.png | sed 's/^/  - /'
        ;;

    *)
        echo "Invalid choice"
        exit 1
        ;;
esac

echo ""
echo "=================================="
echo "Done!"
echo "=================================="
