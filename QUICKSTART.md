# Quick Start Guide

Get up and running with the AI-Driven Code Optimization System in 5 minutes.

## Installation (2 minutes)

### Option 1: Automated Setup (Recommended)

**Windows:**
```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

**Linux/macOS:**
```bash
chmod +x setup.sh && ./setup.sh
```

### Option 2: Manual Setup

```bash
git clone https://github.com/yourusername/small-llm-agent.git
cd small-llm-agent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## First Run (1 minute)

### Demo 1: Single Optimization
```bash
python main.py demo
```

**Expected output:**
```
=== AI Code Optimization Demo ===

Input Code:
result = []
for i in range(len(data)):
    result.append(data[i] * 2)

Selected Technique: vectorization
Confidence: 0.89

Optimized Code:
result = (np.array(data) * 2).tolist()

Reasoning: Detected contiguous memory access with stride 1...
```

### Demo 2: Interactive Mode
```bash
python main.py interactive
```

Paste your Python code and get instant optimization suggestions!

### Demo 3: Full Evaluation
```bash
python main.py evaluate
```

Runs across all 140 examples and shows:
- Technique accuracy: ~85-95%
- Success rate: ~90%
- Category breakdown

## Running Tests (1 minute)

```bash
python -m pytest tests/ -v
```

**Expected:** All tests pass (20-30 tests)

## Training Your First SLM (Optional - 30 minutes)

```bash
# 1. Prepare training data
python main.py prepare-training

# 2. Train on Phi-2 (2.7B params)
python training/train_slm.py --model microsoft/phi-2 --epochs 3

# Output: models/phi2-optimizer/adapter_model.bin
```

## Next Steps

1. **Explore the dataset**: Check `dataset/metadata.json` (140 examples)
2. **Read the docs**: See [README.md](README.md) for full documentation
3. **Run benchmarks**: See [Benchmarks/python_benchmarks/](Benchmarks/python_benchmarks/)
4. **Contribute**: See [CONTRIBUTING.md](CONTRIBUTING.md)

## Common Issues

**Import errors:**
```bash
pip install --upgrade -r requirements.txt
```

**CUDA not available (warning):**
- Training will use CPU (slower but works)
- For GPU support: Install PyTorch with CUDA from pytorch.org

**Permission denied on setup.sh:**
```bash
chmod +x setup.sh
```

## Getting Help

- Open an issue on GitHub
- Check [ARCHITECTURE.md](ARCHITECTURE.md) for system design
- See [METHODOLOGY.md](METHODOLOGY.md) for research details

---

**Ready to optimize some code?** Run `python main.py demo` now!
