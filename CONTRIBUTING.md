# Contributing to AI-Driven Code Optimization System

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/yourusername/small-llm-agent.git
   cd small-llm-agent
   ```
3. **Set up development environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Development Workflow

### 1. Create a Branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Changes
- Follow PEP 8 style guide
- Add type hints to function signatures
- Write docstrings for all public functions
- Keep functions focused and modular

### 3. Write Tests
```bash
# Add tests in tests/ directory
python -m pytest tests/test_your_feature.py -v

# Run all tests
python -m pytest tests/ -v

# Check coverage
python -m pytest tests/ --cov=agents --cov=pipeline --cov-report=html
```

### 4. Commit Changes
```bash
git add .
git commit -m "Add feature: brief description"

# Use conventional commit messages:
# - feat: New feature
# - fix: Bug fix
# - docs: Documentation changes
# - test: Adding tests
# - refactor: Code refactoring
# - perf: Performance improvements
```

### 5. Push and Create Pull Request
```bash
git push origin feature/your-feature-name
```
Then create a Pull Request on GitHub.

## Code Style

### Python Style Guide
- Follow PEP 8
- Maximum line length: 100 characters
- Use 4 spaces for indentation
- Use type hints for function parameters and return values

### Example Function
```python
def optimize_code(code: str, features: dict) -> tuple[str, dict]:
    """
    Optimize Python code using specialized agents.
    
    Args:
        code: Input Python code as string
        features: Dictionary of IR features (loop_depth, memory_stride, etc.)
    
    Returns:
        tuple: (optimized_code, metadata_dict)
            - optimized_code: Transformed code
            - metadata_dict: Contains technique, confidence, reasoning
    
    Raises:
        ValueError: If code is empty or invalid
    """
    if not code.strip():
        raise ValueError("Code cannot be empty")
    
    # Implementation
    return optimized_code, metadata
```

## Adding a New Agent

1. **Create agent file**: `agents/my_agent.py`

```python
from agents.base_agent import BaseAgent
import ast

class MyAgent(BaseAgent):
    """
    Agent for [describe optimization technique].
    
    This agent detects and optimizes [pattern description].
    """
    
    def analyze(self, code: str, features: dict) -> bool:
        """
        Check if MyAgent optimization is applicable.
        
        Args:
            code: Python code to analyze
            features: IR features dictionary
        
        Returns:
            bool: True if optimization applies, False otherwise
        """
        # Detection logic
        return condition
    
    def optimize(self, code: str, params: dict) -> str:
        """
        Apply MyAgent optimization transformation.
        
        Args:
            code: Code to optimize
            params: Optimization parameters
        
        Returns:
            str: Optimized code
        """
        # Transformation logic
        return optimized_code
```

2. **Add tests**: `tests/test_my_agent.py`

```python
import pytest
from agents.my_agent import MyAgent

def test_my_agent_detects_pattern():
    agent = MyAgent()
    code = "# test code"
    features = {"key": "value"}
    assert agent.analyze(code, features) == True

def test_my_agent_optimizes_correctly():
    agent = MyAgent()
    code = "# input code"
    optimized = agent.optimize(code, {})
    assert "expected pattern" in optimized
```

3. **Register in ReasoningAgent**: `agents/reasoning_agent.py`

```python
from agents.my_agent import MyAgent

class ReasoningAgent:
    def __init__(self):
        self.agents = {
            # ... existing agents
            'my_technique': MyAgent(),
        }
```

## Adding Dataset Examples

Examples go in `dataset/metadata.json`:

```json
{
  "id": "my_technique_easy_001",
  "input_code": "# unoptimized code",
  "optimized_code": "# optimized code",
  "technique": "my_technique",
  "category": "my_technique",
  "difficulty": "easy",
  "ir_features": {
    "loop_depth": 1,
    "has_reduction": false,
    "memory_stride": 1
  },
  "parameters": {"param1": "value1"},
  "performance": {
    "speedup": 2.5,
    "baseline_time": 0.1,
    "optimized_time": 0.04
  },
  "reasoning_label": "Explanation of why this optimization works..."
}
```

## Running Benchmarks

Before submitting performance claims:

```bash
# Python benchmarks
cd Benchmarks/python_benchmarks
python run_benchmarks.py

# Full evaluation
python main.py evaluate
```

## Documentation

- Update README.md if adding major features
- Update docstrings for API changes
- Add examples for new functionality

## Pull Request Guidelines

### PR Title Format
```
[Type] Brief description (max 50 chars)

Examples:
- [Feature] Add CSE optimization agent
- [Fix] Correct loop unrolling boundary check
- [Docs] Update installation instructions
```

### PR Description Template
```markdown
## Description
Brief summary of changes

## Motivation
Why is this change needed?

## Changes
- Change 1
- Change 2

## Testing
- [ ] Added unit tests
- [ ] All tests pass
- [ ] Manual testing performed

## Performance Impact
- Baseline: X ms
- After change: Y ms
- Speedup: Z×

## Checklist
- [ ] Code follows style guide
- [ ] Documentation updated
- [ ] Tests added/updated
- [ ] No breaking changes (or documented)
```

## Issue Guidelines

### Bug Reports
```markdown
**Description**: Clear description of bug

**To Reproduce**:
1. Step 1
2. Step 2
3. See error

**Expected Behavior**: What should happen

**Actual Behavior**: What actually happens

**Environment**:
- OS: Windows 11 / Ubuntu 22.04 / macOS 13
- Python: 3.11.7
- PyTorch: 2.1.2
```

### Feature Requests
```markdown
**Feature Description**: What feature do you want?

**Use Case**: Why is this useful?

**Proposed Implementation**: How could this work?

**Alternatives Considered**: Other approaches?
```

## Code Review Process

1. Maintainers review PRs within 3-5 business days
2. Address review feedback promptly
3. Keep PRs focused (one feature/fix per PR)
4. Ensure CI passes before requesting review

## Questions?

- Open an issue for questions
- Check existing issues first
- Be respectful and constructive

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
