# System Architecture

## Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                   AI-Assisted Code Optimization                  │
│                        Master-Level Project                       │
└─────────────────────────────────────────────────────────────────┘

Input Code → Feature Extraction → Reasoning → Agent Selection → Optimization
     ↓              ↓                  ↓             ↓                 ↓
  C/C++       IR Features        Heuristic/SLM    Best Agent    Optimized Code
  Python                                                              ↓
                                                              C++ Benchmarks
```

## Component Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                           User Interface                              │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  main.py                                                       │   │
│  │  - Demo mode        - Evaluate mode      - Interactive mode   │   │
│  │  - Samples mode     - Prepare training   - CLI interface      │   │
│  └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
                                    ↓
┌──────────────────────────────────────────────────────────────────────┐
│                      Optimization Pipeline                            │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  pipeline/optimization_pipeline.py                            │   │
│  │  - optimize_code()      - batch_optimize()                    │   │
│  │  - evaluate_on_dataset() - compare_with_ground_truth()        │   │
│  └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
                                    ↓
┌──────────────────────────────────────────────────────────────────────┐
│                         Reasoning Agent                               │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  agents/reasoning_agent.py                                    │   │
│  │  - select_optimization()  - _score_agent()                    │   │
│  │  - optimize()            - _explain_selection()               │   │
│  └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
                                    ↓
                          ┌─────────┴─────────┐
                          │   Agent Registry   │
                          └─────────┬─────────┘
                ┌─────────────┬─────┴────┬─────────────┐
                ↓             ↓          ↓             ↓
┌──────────────────┐ ┌────────────┐ ┌──────────┐ ┌──────────┐
│ Vectorization    │ │  Unrolling │ │  Tiling  │ │   DCE    │
│     Agent        │ │   Agent    │ │  Agent   │ │  Agent   │
├──────────────────┤ ├────────────┤ ├──────────┤ ├──────────┤
│ • Pattern match  │ │ • Factor   │ │ • Tile   │ │ • Unused │
│ • SIMD width     │ │   selection│ │   sizing │ │   vars   │
│ • Intrinsics     │ │ • Body     │ │ • Nested │ │ • Dead   │
│ • AVX/AVX2       │ │   replication│  loops   │ │   loops  │
└──────────────────┘ └────────────┘ └──────────┘ └──────────┘
```

## Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                          Dataset                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  dataset/metadata.json (140 examples)                     │   │
│  │  - input_code       - optimized_code    - ir_features    │   │
│  │  - technique        - parameters        - reasoning       │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────┐
│                    Training Data Preparation                     │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  training/prepare_training_data.py                        │   │
│  │  - create_instruction_format()                            │   │
│  │  - create_huggingface_dataset()                           │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                    ↓
                    ┌───────────────────────────┐
                    │   Instruction Data        │
                    │   • train.jsonl           │
                    │   • validation.jsonl      │
                    └───────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────┐
│                         SLM Training                             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  training/train_slm.py                                    │   │
│  │  - Load model (Phi-2, Qwen, etc.)                        │   │
│  │  - Apply LoRA/QLoRA                                       │   │
│  │  - Fine-tune on optimization tasks                        │   │
│  │  - Save checkpoints                                       │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                    ↓
                         ┌─────────────────┐
                         │  Trained Model   │
                         │  (Future: Replace│
                         │   heuristics)    │
                         └─────────────────┘
```

## Benchmark Integration

```
┌─────────────────────────────────────────────────────────────────┐
│                   Python Optimization System                     │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Generates optimized C++ code                             │   │
│  │  • Vectorized loops (AVX/AVX2)                           │   │
│  │  • Unrolled loops                                        │   │
│  │  • Tiled/blocked algorithms                              │   │
│  │  • Cleaned code                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────┐
│               C++ Benchmark Suite                                │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Benchmarks/high-performance-compiler-design/             │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐         │   │
│  │  │   GEMM     │  │  Cholesky  │  │    FFT     │         │   │
│  │  │  Benchmark │  │  Benchmark │  │ Benchmark  │         │   │
│  │  └────────────┘  └────────────┘  └────────────┘         │   │
│  │  - Baseline implementations                              │   │
│  │  - MKL reference (optional)                              │   │
│  │  - AI-generated variants                                 │   │
│  │  - Google Benchmark framework                            │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                    ↓
                    ┌───────────────────────────┐
                    │   Performance Metrics     │
                    │   • Execution time        │
                    │   • Speedup vs baseline   │
                    │   • Cache performance     │
                    └───────────────────────────┘
```

## Agent Decision Logic

```
Input: Code + IR Features
         ↓
    ┌────────────────┐
    │ Feature Vector │
    └────────────────┘
         ↓
    ┌────────────────────────────────────────────┐
    │         Reasoning Agent                    │
    │  ┌──────────────────────────────────────┐ │
    │  │  For each agent:                     │ │
    │  │    if can_optimize(code, features):  │ │
    │  │      score = calculate_score()       │ │
    │  └──────────────────────────────────────┘ │
    └────────────────────────────────────────────┘
         ↓
    ┌────────────────┐
    │  Score Matrix  │
    │  Vec:  0.85    │
    │  Unr:  0.60    │
    │  Tile: 0.45    │
    │  DCE:  0.30    │
    └────────────────┘
         ↓
    Select highest → Vectorization Agent
         ↓
    Apply optimization
         ↓
    Optimized Code
```

## Scoring Heuristics

### Vectorization Score
```
Base: 0.5
+ 0.2  if memory_stride == 1
+ 0.15 if not branch_in_loop
+ 0.15 if vector_width >= 8
+ 0.1  if dependency_cycles == 0
────────
Max: 1.0
```

### Tiling Score
```
Base: 0.5
+ 0.25 if loop_depth >= 2
+ 0.2  if working_set > 100KB
+ 0.1  if 50KB < working_set < 100KB
+ 0.15 if matrix_shape present
────────
Max: 1.0
```

### Unrolling Score
```
Base: 0.5
+ 0.2  if has_reduction
+ 0.15 if dependency_cycles <= 1
+ 0.15 if working_set < 50KB
────────
Max: 1.0
```

### DCE Score
```
Base: 0.5
+ 0.3  if control_flow_complexity >= 2
- 0.1  (lower priority adjustment)
────────
Max: 0.8
```

## File Organization

```
small-llm-agent/
├── agents/                    # Optimization agents
│   ├── __init__.py
│   ├── base_agent.py         # Abstract base + registry
│   ├── vectorization_agent.py
│   ├── unrolling_agent.py
│   ├── tiling_agent.py
│   ├── dce_agent.py
│   └── reasoning_agent.py    # Meta-agent
│
├── dataset/                   # Training data
│   ├── __init__.py
│   ├── metadata.json         # 140 labeled examples
│   └── dataset_loader.py
│
├── pipeline/                  # Optimization pipeline
│   ├── __init__.py
│   └── optimization_pipeline.py
│
├── training/                  # SLM training
│   ├── __init__.py
│   ├── prepare_training_data.py
│   └── train_slm.py          # LoRA/QLoRA
│
├── tests/                     # Test suites
│   ├── __init__.py
│   ├── test_agents.py
│   ├── test_pipeline.py
│   └── benchmark_comparison.py
│
├── Benchmarks/                # C++ benchmarks
│   └── high-performance-compiler-design/
│
├── .github/                   # Documentation
│   └── copilot-instructions.md
│
├── main.py                    # CLI interface
├── requirements.txt           # Dependencies
├── README.md                  # Project docs
├── PROJECT_STATUS.md          # Status report
├── setup.ps1                  # Windows setup
└── setup.sh                   # Linux/Mac setup
```

## Technology Stack

```
┌───────────────────────────────────────────────────┐
│                  Python 3.8+                      │
└───────────────────────────────────────────────────┘
                      ↓
┌───────────────────────────────────────────────────┐
│              ML & Training                        │
│  • PyTorch 2.0+          • Transformers 4.36+    │
│  • PEFT (LoRA)           • Datasets              │
│  • Accelerate            • BitsAndBytes (QLoRA)  │
└───────────────────────────────────────────────────┘
                      ↓
┌───────────────────────────────────────────────────┐
│           Data Processing                         │
│  • NumPy                 • Pandas                 │
│  • JSON                  • Regex                  │
└───────────────────────────────────────────────────┘
                      ↓
┌───────────────────────────────────────────────────┐
│             Testing & Quality                     │
│  • pytest                • unittest               │
│  • Black                 • Flake8                 │
└───────────────────────────────────────────────────┘
                      ↓
┌───────────────────────────────────────────────────┐
│          C++ Benchmarks                           │
│  • CMake                 • Google Benchmark       │
│  • Intel MKL             • GTest                  │
│  • AVX/AVX2              • C++17                  │
└───────────────────────────────────────────────────┘
```

## Deployment Flow

```
1. Setup           →  2. Prepare Data    →  3. Train SLM
   setup.ps1           prepare_training      train_slm.py
                       ↓
                   instruction_data.json

4. Evaluate       →  5. Integrate       →  6. Benchmark
   main.py evaluate    C++ code             benchmark_comparison.py
   ↓
   validation_results.json
```

This architecture supports master-level research in:
- Compiler optimization
- Machine learning for code
- LLM fine-tuning
- Performance engineering
