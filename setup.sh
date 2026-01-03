#!/bin/bash

echo "=============================================="
echo "AI-Assisted Code Optimization System"
echo "Project Setup"
echo "=============================================="
echo ""

# Check Python version
echo "Checking Python version..."
python3 --version
if [ $? -ne 0 ]; then
    echo "Error: Python not found. Please install Python 3.8 or higher."
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping creation."
else
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "Creating directories..."
directories=("models" "logs" "training/hf_dataset" "outputs")
for dir in "${directories[@]}"; do
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        echo "✓ Created $dir/"
    fi
done

# Run quick validation
echo ""
echo "=============================================="
echo "Running validation..."
echo "=============================================="
python -c "from agents import ReasoningAgent; print('✓ Agents module loaded successfully')"
python -c "from pipeline import OptimizationPipeline; print('✓ Pipeline module loaded successfully')"
python -c "from dataset import load_dataset; print('✓ Dataset module loaded successfully')"

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "Next steps:"
echo "  1. Run demo: python main.py demo"
echo "  2. Evaluate: python main.py evaluate"
echo "  3. Prepare training data: python main.py prepare-training"
echo "  4. Train SLM: python training/train_slm.py"
echo ""
echo "For interactive mode: python main.py interactive"
echo "To see all options: python main.py --help"
echo ""
