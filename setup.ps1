# Project Setup and Quick Start Guide

Write-Output "=============================================="
Write-Output "AI-Assisted Code Optimization System"
Write-Output "Project Setup"
Write-Output "=============================================="
Write-Output ""

# Check Python version
Write-Output "Checking Python version..."
python --version
if ($LASTEXITCODE -ne 0) {
    Write-Output "Error: Python not found. Please install Python 3.8 or higher."
    exit 1
}

# Create virtual environment
Write-Output ""
Write-Output "Creating virtual environment..."
if (Test-Path "venv") {
    Write-Output "Virtual environment already exists. Skipping creation."
} else {
    python -m venv venv
    Write-Output "✓ Virtual environment created"
}

# Activate virtual environment
Write-Output ""
Write-Output "Activating virtual environment..."
& ".\venv\Scripts\Activate.ps1"

# Upgrade pip
Write-Output ""
Write-Output "Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
Write-Output ""
Write-Output "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
Write-Output ""
Write-Output "Creating directories..."
$directories = @("models", "logs", "training/hf_dataset", "outputs")
foreach ($dir in $directories) {
    if (!(Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Write-Output "✓ Created $dir/"
    }
}

# Run quick validation
Write-Output ""
Write-Output "=============================================="
Write-Output "Running validation..."
Write-Output "=============================================="
python -c "from agents import ReasoningAgent; print('✓ Agents module loaded successfully')"
python -c "from pipeline import OptimizationPipeline; print('✓ Pipeline module loaded successfully')"
python -c "from dataset import load_dataset; print('✓ Dataset module loaded successfully')"

Write-Output ""
Write-Output "=============================================="
Write-Output "Setup Complete!"
Write-Output "=============================================="
Write-Output ""
Write-Output "Next steps:"
Write-Output "  1. Run demo: python main.py demo"
Write-Output "  2. Evaluate: python main.py evaluate"
Write-Output "  3. Prepare training data: python main.py prepare-training"
Write-Output "  4. Train SLM: python training/train_slm.py"
Write-Output ""
Write-Output "For interactive mode: python main.py interactive"
Write-Output "To see all options: python main.py --help"
Write-Output ""
