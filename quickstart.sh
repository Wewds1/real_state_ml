#!/usr/bin/env bash
# Quick start script for the Real Estate ML project

set -e

echo "=========================================="
echo "Real Estate ML - Quick Start"
echo "=========================================="
echo ""

# Check Python
echo "✓ Checking Python installation..."
python --version

# Activate venv
echo "✓ Setting up virtual environment..."
if [ ! -d "venv" ]; then
    python -m venv venv
fi

# Source activation script
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Install dependencies
echo "✓ Installing dependencies..."
pip install -q -r requirements.txt

# Process data
echo "✓ Processing data..."
python scripts/process_data.py

# Train model
echo "✓ Training model..."
python scripts/train_model.py

# Run tests
echo "✓ Running tests..."
python -m pytest tests/ -q

# Instructions
echo ""
echo "=========================================="
echo "Setup Complete! 🎉"
echo "=========================================="
echo ""
echo "To start the API server:"
echo "  python -m uvicorn src.api:app --host 0.0.0.0 --port 7000"
echo ""
echo "Then open in browser:"
echo "  http://localhost:7000/"
echo ""
echo "API documentation:"
echo "  http://localhost:7000/docs"
echo ""
