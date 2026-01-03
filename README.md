# Agentic AI Code Optimizer

Automatically optimize your Python code using AI agents.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## What Does It Do?

Takes slow, unoptimized Python code and makes it faster using specialized AI agents that detect and apply optimizations like:
- **Vectorization** (using NumPy instead of loops)
- **Loop Unrolling** 
- **Cache Tiling**
- **Dead Code Elimination**

---

## Quick Setup

### 1. Clone and Install

```bash
# Clone the repository
git clone https://github.com/yourusername/small-llm-agent.git
cd small-llm-agent

# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## How to Use It

### Option 1: Command Line Demo

```bash
# See a quick example
python main.py demo

# Try it on your own code (interactive mode)
python main.py interactive
```

### Option 2: Optimize Your Own Code (Python API)

**Step 1:** Create a Python script with your code:

```python
# my_optimizer.py
from pipeline.optimization_pipeline import OptimizationPipeline

# Initialize the optimizer
pipeline = OptimizationPipeline()

# YOUR CODE GOES HERE - Just paste it as a string
your_code = """
x = 10
y = 20
z = x + y
result = z
unused_var = 100
another_unused = 'hello'
final_result = result
"""

# Optimize it
optimized_code, info = pipeline.optimize(your_code)

# See the results
print("Original Code:")
print(your_code)
print("\n" + "="*50 + "\n")
print("Optimized Code:")
print(optimized_code)
print(f"\nTechnique Used: {info['technique']}")
print(f"Confidence: {info['confidence']:.2f}")
```

**Step 2:** Run it:
```bash
python my_optimizer.py
```

**Output:**
```
Original Code:
x = 10
y = 20
z = x + y
result = z
unused_var = 100
another_unused = 'hello'
final_result = result

==================================================

Optimized Code:
x = 10
y = 20
z = x + y
final_result = z

Technique Used: dce
Confidence: 0.95
```

---

## Using Your Own Code File

If you have a Python file you want to optimize:

```python
# optimize_my_file.py
from pipeline.optimization_pipeline import OptimizationPipeline

# Initialize
optimizer = OptimizationPipeline()

# Read your code from a file
with open('your_code.py', 'r') as f:
    your_code = f.read()

# Optimize it
optimized, metadata = optimizer.optimize(your_code)

# Save the optimized version
with open('your_code_optimized.py', 'w') as f:
    f.write(optimized)

print(f"✓ Optimized! Used technique: {metadata['technique']}")
print(f"✓ Saved to: your_code_optimized.py")
```

## Complete Example (Dead Code Elimination)

Here's a full working example showing DCE optimization:

```python
from pipeline.optimization_pipeline import OptimizationPipeline

# Initialize pipeline
optimizer = OptimizationPipeline()

# Example: Code with unused variables
code_with_dead_code = """
def calculate_total(prices, tax_rate):
    # Used variables
    subtotal = sum(prices)
    tax = subtotal * tax_rate
    total = subtotal + tax
    
    # Dead code - these are never used!
    unused_discount = 0.1
    unused_message = 'Hello'
    temp_var = 42
    
    return total
"""

# Optimize it
optimized_code, info = optimizer.optimize(code_with_dead_code)

print("BEFORE:")
print(code_with_dead_code)
print("\n" + "="*60 + "\n")
print("AFTER:")
print(optimized_code)
print(f"\nTechnique: {info['technique']}")
print(f"Confidence: {info['confidence']:.2f}")
```

**Output:**
```python
BEFORE:
def calculate_total(prices, tax_rate):
    subtotal = sum(prices)
    tax = subtotal * tax_rate
    total = subtotal + tax
    unused_discount = 0.1
    unused_message = 'Hello'
    temp_var = 42
    return total

============================================================

AFTER:
def calculate_total(prices, tax_rate):
    subtotal = sum(prices)
    tax = subtotal * tax_rate
    total = subtotal + tax
    return total

Technique: dce
Confidence: 0.92
```

---

## Running Tests

```bash
# Make sure everything works
python -m pytest tests/ -v
```

---

## Troubleshooting

**Problem: Import errors**
```bash
pip install --upgrade -r requirements.txt
```

**Problem: Python version too old**
- Need Python 3.9 or higher
- Check: `python --version`

---

## That's It!

You now have an AI that optimizes your Python code. Feed it slow code, get back faster code.

For detailed documentation see:
- [ARCHITECTURE.md](ARCHITECTURE.md) - How it works internally
- [CONTRIBUTING.md](CONTRIBUTING.md) - How to contribute

## License

MIT License - see [LICENSE](LICENSE) file.

---

**Questions?** Open an issue on GitHub.
