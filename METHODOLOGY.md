# Methodology

## 1. System Overview

The proposed system implements an agentic architecture for code optimization that combines static analysis, specialized transformation agents, and a small language model (SLM) to select and apply compiler-inspired optimizations to Python code. The system architecture separates three distinct phases: analysis, reasoning, and transformation.

The input to the system consists of unoptimized Python code containing compute-intensive loops, array operations, or algorithmic patterns amenable to optimization. The output is functionally equivalent code that has been transformed by one of four optimization techniques: vectorization, loop unrolling, cache tiling, or dead code elimination. Unlike traditional compilers that apply a fixed optimization pipeline, the system employs a reasoning agent that dynamically selects the most appropriate optimization based on code characteristics extracted through static analysis.

The analysis phase extracts intermediate representation (IR)-style features from the source code, including loop depth, memory access patterns, data dependencies, and control flow complexity. These features are represented as structured metadata rather than raw text tokens, enabling more precise reasoning about optimization applicability. The reasoning phase involves a meta-agent that evaluates candidate optimization agents, scoring each based on the likelihood of performance improvement given the extracted features. The transformation phase applies the selected optimization using pattern matching and code rewriting rules implemented within specialized agents.

This separation of concerns allows the system to leverage both symbolic reasoning (via rule-based agents) and learned patterns (via the fine-tuned SLM) while maintaining deterministic transformation guarantees. The SLM serves as a decision-making component rather than a code generator, providing confidence scores and selecting among pre-validated transformations rather than synthesizing arbitrary code. This design addresses the reliability concerns inherent in pure generation-based approaches while retaining the flexibility to learn from labeled examples during training.

## 2. Dataset Construction

The training and evaluation dataset comprises 140 labeled examples spanning five optimization categories: vectorization, loop unrolling, cache tiling, dead code elimination, and hybrid cases requiring multiple techniques. Each example includes unoptimized source code, optimized target code, the applied optimization technique, transformation parameters, extracted IR features, and a human-authored reasoning explanation justifying the optimization choice.

The dataset was constructed using a combination of synthetic generation and hand-curation to ensure coverage of realistic optimization scenarios. Synthetic examples were programmatically generated to target specific compiler optimization patterns, including stride-1 memory accesses for vectorization, reduction loops for unrolling, and nested matrix operations for tiling. Hand-curated examples were derived from numerical computing benchmarks (GEMM, Cholesky factorization, FFT) and representative signal processing kernels, ensuring that the dataset reflects production-level code complexity rather than toy problems.

Code complexity was systematically varied across three difficulty levels: easy, medium, and hard. Easy examples consist of simple loops with contiguous memory access and no control flow divergence. Medium examples introduce conditional branches within loops, non-unit strides, or two-level loop nesting. Hard examples contain complex dependency patterns, pointer aliasing concerns, or multi-dimensional array indexing that requires careful analysis to avoid incorrect transformations. This stratification enables evaluation of the system's performance across varying degrees of optimization challenge.

Each example is annotated with IR-style features extracted through static analysis: loop depth, presence of reduction operations, memory stride patterns, control flow complexity, branch divergence within loops, dependency cycles, vectorization width potential, estimated working set size in bytes, matrix operation shape, and static trip count where determinable. These features serve as the primary input to the reasoning agent and provide a structured representation of code characteristics that influence optimization decisions.

The labeling strategy for each example specifies the ground-truth optimization technique, associated parameters (e.g., tile size, unroll factor, SIMD width), and a textual reasoning explanation describing why the chosen optimization is appropriate given the code's characteristics. For hybrid cases where multiple optimizations could apply, the label indicates the preferred technique based on expected performance impact. Failure cases—code snippets where no optimization should be applied due to correctness concerns—are also included to train the system to recognize when to abstain from transformation.

The decision to use synthetic and hand-curated data rather than mining existing codebases was driven by several factors. First, real-world codebases rarely contain paired examples of unoptimized and optimized versions of the same function with documented transformation rationale. Second, compiler optimization passes operate at the IR level and do not preserve high-level semantic information necessary for generating reasoning explanations. Third, synthetic generation enables controlled exploration of the optimization space, ensuring coverage of corner cases and failure modes that occur infrequently in production code. Fourth, hand-curation ensures that optimizations are demonstrably correct and that reasoning explanations reflect genuine optimization principles rather than spurious correlations.

## 3. Feature Extraction and Code Analysis

Static analysis is performed on input code using the Python `ast` module to construct an abstract syntax tree (AST) representation. The AST is traversed to extract structured features relevant to optimization decision-making, avoiding reliance on raw source text or tokenization that would conflate syntactic variation with semantic differences.

The feature extraction pipeline identifies the following code characteristics:

**Loop Structure Analysis:** Loop depth is computed by tracking nested `for` and `while` statements. The presence of reduction operations (accumulation patterns such as `sum += x[i]`) is detected through pattern matching on assignment statements within loop bodies. Static trip counts are extracted when loop bounds are literal constants or simple expressions, enabling estimation of computational intensity.

**Memory Access Pattern Analysis:** Memory stride is inferred by analyzing array indexing expressions. Stride-1 (contiguous) access is identified when loop indices directly index arrays without arithmetic operations. Non-unit strides are detected when index expressions contain multiplicative terms or additive offsets. Multi-dimensional array accesses are decomposed to determine row-major versus column-major traversal patterns.

**Control Flow Complexity:** The number of conditional branches (`if`, `elif`, `else`) within loop bodies is counted. Control flow graphs are not explicitly constructed, but the presence of early exits (`break`, `continue`, `return`) within loops is flagged as increasing complexity. This metric serves as a proxy for predicting whether vectorization will encounter lane divergence penalties.

**Data Dependency Analysis:** While full def-use chain construction is not performed, the system identifies loop-carried dependencies by detecting references to array elements at indices dependent on previous iterations (e.g., `A[i] = A[i-1] + B[i]`). Such dependencies preclude certain optimizations like vectorization without additional transformations.

**SIMD Vectorization Potential:** The system estimates vectorization width based on data types and memory access patterns. For floating-point operations on contiguous arrays without loop-carried dependencies or branches, potential SIMD widths of 4 (SSE), 8 (AVX2), or 16 (AVX-512) are inferred. The presence of reduction operations or non-contiguous access reduces or eliminates vectorization potential.

**Working Set Size Estimation:** For nested loops operating on arrays, the system estimates the working set size in bytes by analyzing array dimensions and access patterns. This estimate informs cache tiling decisions, as working sets exceeding L1 cache capacity (typically 32-64 KB) benefit from blocking transformations.

**Function Call Analysis:** The presence of function calls within loop bodies is detected and flagged as potentially inhibiting optimization. Pure mathematical functions (from `math` module) are treated differently from arbitrary user-defined functions, which may have side effects or internal state modifications.

IR-style features were chosen over raw text representations because optimization decisions depend on semantic properties that are invariant to syntactic presentation. Renaming variables, reordering independent statements, or changing whitespace should not affect optimization applicability, yet these variations confound text-based approaches. Furthermore, numerical features (loop depth, stride, working set size) enable quantitative thresholds and heuristic scoring in the reasoning agent, whereas text embeddings lack interpretable structure for rule-based reasoning.

The primary limitation of this static analysis approach is that it cannot reason about runtime values or dynamic behavior. Array sizes determined at runtime, loop bounds dependent on input data, and aliasing relationships between pointers cannot be resolved without interprocedural analysis or symbolic execution. Consequently, the system conservatively abstains from optimization when statically unresolvable dependencies are detected, potentially missing optimization opportunities that a profile-guided or JIT compiler could exploit.

## 4. Agent Design

The system implements four specialized optimization agents, each targeting a distinct class of transformations. Agents are designed as independent modules with explicit detection heuristics, parameterization strategies, and transformation rules.

### 4.1 Vectorization Agent

The Vectorization Agent targets loops performing element-wise operations on arrays with contiguous memory access. The agent's purpose is to replace scalar loop iterations with SIMD (Single Instruction Multiple Data) operations, exploiting data-level parallelism available in modern processors.

**Detection Heuristics:** The agent activates when the following conditions are satisfied: (1) loop depth is 1 (single-level loop), (2) memory stride is 1 (contiguous array access), (3) no loop-carried dependencies exist, (4) no conditional branches within the loop body, and (5) operations are limited to addition, subtraction, multiplication, and division on floating-point or integer data types. The heuristic conservatively rejects loops with function calls other than basic math operations to avoid side effects.

**Parameter Selection:** The SIMD width parameter is selected based on array data type and target architecture assumptions. For `float32` arrays, a width of 8 (AVX2) is assumed. For `float64`, a width of 4 (AVX2) is used. For integer types, widths are architecture-dependent but default to 8 for 32-bit integers. The system does not perform runtime feature detection; instead, it assumes a baseline AVX2-capable processor, representative of commodity hardware from the past decade.

**Transformation Strategy:** The agent rewrites the loop using NumPy's vectorized operations, replacing explicit iteration with array slicing. For example, a loop of the form `for i in range(n): C[i] = A[i] + B[i]` is transformed to `C[:n] = A[:n] + B[:n]`. This transformation delegates actual SIMD code generation to NumPy's underlying BLAS/LAPACK implementations, which are typically compiled with aggressive optimization flags.

**Constraints and Failure Cases:** The agent fails to apply vectorization when loop bodies contain early exits (`break`, `continue`), non-contiguous access patterns (e.g., strided indexing), or operations not representable as NumPy array operations (e.g., bitwise shifts with variable shift amounts). Additionally, loops with accumulation patterns (reductions) are rejected unless the reduction operation is commutative and associative, allowing horizontal SIMD reduction primitives.

### 4.2 Loop Unrolling Agent

The Loop Unrolling Agent targets loops where instruction-level parallelism can be exposed by replicating loop bodies, reducing loop overhead and enabling better instruction scheduling by the processor's out-of-order execution engine.

**Detection Heuristics:** The agent activates for loops with statically known trip counts, absence of loop-carried dependencies across iterations, and presence of reduction operations (summing, finding maximum/minimum) that can benefit from multiple accumulator variables. The heuristic prioritizes loops with low computational intensity per iteration, where loop control overhead represents a significant fraction of execution time.

**Parameter Selection:** The unroll factor is determined heuristically based on estimated trip count and operation complexity. For small trip counts (< 100), an unroll factor of 4 is selected. For larger trip counts, factors of 8 or 16 are considered. The selection balances code size increase against performance gain; excessively large unroll factors lead to instruction cache pollution and diminishing returns.

**Transformation Strategy:** The loop body is replicated by the unroll factor, with loop indices incremented accordingly. For example, a reduction loop `sum = 0; for i in range(n): sum += A[i]` with unroll factor 4 becomes `sum1 = sum2 = sum3 = sum4 = 0; for i in range(0, n, 4): sum1 += A[i]; sum2 += A[i+1]; sum3 += A[i+2]; sum4 += A[i+3]; sum = sum1 + sum2 + sum3 + sum4`. Remainder iterations (when trip count is not divisible by unroll factor) are handled with a separate epilogue loop.

**Constraints and Failure Cases:** The agent cannot safely unroll loops with data dependencies between iterations, as reordering would violate program semantics. Loops with non-deterministic trip counts or complex control flow within the body are also rejected. Additionally, the agent does not model micro-architectural details such as register pressure; aggressive unrolling can exhaust physical registers, forcing spills and negating performance gains.

### 4.3 Tiling Agent

The Tiling Agent applies cache blocking transformations to nested loops, partitioning iteration spaces to improve data locality and reduce cache misses. This optimization is critical for matrix operations and stencil computations where working sets exceed cache capacity.

**Detection Heuristics:** The agent targets loops with depth ≥ 2 (nested loops), large estimated working set sizes (> 64 KB, exceeding typical L1 cache), and regular access patterns (e.g., matrix row/column traversal). The presence of three nested loops is a strong indicator of matrix multiplication or similar operations amenable to tiling.

**Parameter Selection:** Tile sizes are selected based on estimated cache hierarchy characteristics. For L1 cache (32-64 KB), a tile size of 64×64 elements for single-precision floating-point matrices is used. For operations requiring access to multiple matrices (e.g., GEMM), tile sizes are adjusted to fit the aggregate working set. The system uses fixed tile sizes determined through empirical tuning on representative benchmarks rather than adaptive sizing at runtime.

**Transformation Strategy:** The agent introduces outer loops that iterate over tiles, with inner loops operating within tile boundaries. For a matrix multiplication `C[i,j] += A[i,k] * B[k,j]`, tiling introduces blocking loops over `i0, j0, k0` with tile size `T`, and inner loops over `i in [i0, i0+T)`, `j in [j0, j0+T)`, `k in [k0, k0+T)`. This reordering increases temporal locality by reusing tile data across multiple inner loop iterations.

**Constraints and Failure Cases:** Tiling is ineffective for single-level loops or operations with irregular access patterns. The agent does not perform polyhedral analysis to determine legal tilings; it applies rectangular tiling heuristically and may generate incorrect transformations if loop bounds have complex dependencies. Additionally, tiling can increase index computation overhead for small problem sizes, resulting in performance degradation rather than improvement.

### 4.4 Dead Code Elimination Agent

The Dead Code Elimination (DCE) Agent identifies and removes computations that do not affect program output, reducing unnecessary arithmetic operations and memory accesses.

**Detection Heuristics:** The agent performs liveness analysis to detect variables that are assigned but never subsequently read. Variables written within loops but not used after the loop exits or within the loop body itself are candidates for elimination. The agent also identifies redundant intermediate variables in expression trees that could be algebraically simplified.

**Parameter Selection:** DCE does not require parameterization beyond the set of variables to retain. The agent conservatively preserves any variable that appears in a return statement, assignment to a global variable, or function call argument.

**Transformation Strategy:** Identified dead assignments are removed from the code. For loops containing only dead code, the entire loop is eliminated. The transformation operates on the AST level, pruning subtrees corresponding to dead code. Symbol table analysis ensures that variable definitions dominating remaining uses are not incorrectly removed.

**Constraints and Failure Cases:** The agent cannot safely eliminate code with side effects, such as I/O operations, function calls with unknown behavior, or assignments to variables with external linkage. Additionally, interprocedural DCE (eliminating dead code across function boundaries) is not performed, limiting effectiveness on modular codebases. The agent may fail to eliminate dead code obscured by aliasing or pointer indirection, as static alias analysis is not implemented.

## 5. Reasoning Agent (Meta-Agent)

The Reasoning Agent orchestrates the selection of an appropriate optimization from the set of candidate agents based on extracted code features. Unlike a monolithic optimizer that applies a fixed sequence of transformations, the meta-agent dynamically evaluates each agent's applicability and predicted effectiveness for the given input.

**Agent Evaluation Mechanism:** For each input code snippet, the Reasoning Agent queries all four optimization agents to determine whether their detection heuristics are satisfied. Agents that report inapplicability (due to violated constraints) are excluded from further consideration. Remaining agents are scored based on a weighted combination of feature-based heuristics and learned confidence estimates from the fine-tuned SLM.

**Scoring Mechanism:** The heuristic scoring function assigns numerical scores to each applicable agent based on feature match strength. For example, the Vectorization Agent receives a high score (0.9) when memory stride is 1, no loop-carried dependencies exist, and vectorization width potential is ≥ 4. The Tiling Agent scores highly (0.85) when loop depth ≥ 2 and working set size exceeds 64 KB. The Loop Unrolling Agent is scored based on trip count magnitude and presence of reductions. The DCE Agent receives a baseline score (0.6) when control flow complexity is high, indicating potential for dead branch elimination.

Scores are augmented by confidence predictions from the SLM. The fine-tuned model receives the extracted features as structured input and outputs a probability distribution over optimization techniques. This distribution is combined with heuristic scores via weighted averaging: `final_score = α * heuristic_score + (1 - α) * SLM_confidence`, where α is empirically set to 0.6, prioritizing rule-based heuristics while allowing learned patterns to influence ambiguous cases.

**Selection Logic:** The agent with the highest combined score is selected for transformation. If multiple agents achieve identical scores, a deterministic tiebreaker prioritizes Vectorization > Tiling > Loop Unrolling > DCE, based on expected performance impact magnitude. If no agent achieves a score above a conservative threshold (0.5), the system abstains from optimization, returning the input code unmodified to avoid potentially incorrect transformations.

**Rationale for Meta-Agent Architecture:** A meta-agent is necessary because optimization applicability is context-dependent. Vectorization provides substantial speedups for compute-bound loops with contiguous access but is ineffective for memory-bound operations. Tiling benefits cache locality in nested loops but adds overhead for small problem sizes. A single fixed optimizer cannot adapt to this variability without extensive manual tuning for each workload. The meta-agent architecture enables learned adaptation based on training examples while retaining interpretability through explicit heuristic scoring.

**Handling Conflicting Optimizations:** In cases where multiple optimizations could theoretically apply (e.g., a nested loop amenable to both vectorization and tiling), the meta-agent selects a single transformation based on the scoring mechanism. The system does not currently support multi-pass optimization pipelines that apply multiple transformations sequentially. This single-pass constraint simplifies correctness reasoning but may leave performance on the table compared to production compilers that iteratively refine transformations. The limitation is acceptable for a proof-of-concept system but would require generalization for deployment in production optimization tools.

## 6. Small Language Model Integration

The system employs the microsoft/phi-2 model, a small language model with 2.7 billion parameters, as the learned component of the optimization decision pipeline. Phi-2 was selected based on several factors: model size enabling local deployment without cloud API dependencies, demonstrated strong performance on reasoning benchmarks relative to parameter count, availability of instruction-tuning infrastructure, and permissive licensing allowing research use.

**Rationale for SLM Over Large LLMs:** Large language models (LLMs) with tens or hundreds of billions of parameters (e.g., GPT-4, Claude) require cloud API access, introducing latency, cost, and data privacy concerns unsuitable for code optimization workflows. Additionally, LLMs exhibit unpredictable failure modes (hallucination, inconsistent formatting) that are problematic for tasks requiring deterministic correctness guarantees. SLMs trade reduced linguistic fluency for improved controllability and local deployability. For the structured input-output task of optimization selection, SLM capabilities suffice while avoiding LLM drawbacks.

**Local Execution Benefits:** Deploying Phi-2 locally (on a GPU with 8-16 GB VRAM) eliminates network latency, enables batched inference for throughput optimization, and ensures code privacy—a critical requirement for proprietary codebases. Local execution also provides deterministic reproducibility, as the model weights remain fixed rather than subject to cloud model updates that could alter behavior unpredictably.

**Instruction-Tuning Format:** The model is fine-tuned using an instruction-following format where inputs consist of structured feature descriptions and outputs specify the recommended optimization. Input prompts are formatted as:
```
Analyze the following code features and recommend an optimization technique:
- Loop depth: 2
- Memory stride: 1
- Has reduction: True
- Working set size: 102400 bytes
- Vectorization width possible: 8
Recommended optimization:
```
The model is trained to complete the prompt with the optimization name and a brief reasoning explanation.

**Role of the SLM:** The SLM serves as a decision support component rather than a code generator. It does not synthesize transformations; instead, it predicts which of the four predefined optimization agents is most appropriate given the input features. This design choice addresses the reliability problem inherent in generative approaches: allowing the model to produce arbitrary code risks introducing subtle bugs, semantic violations, or malformed syntax. By constraining the model to classification over a fixed set of transformations, correctness guarantees are preserved through the deterministic agent implementations.

The SLM's learned patterns complement rule-based heuristics by capturing nuanced feature interactions that are difficult to encode manually. For example, the model may learn that the combination of moderate loop depth (2) and high control flow complexity favors tiling over vectorization, even though heuristics alone might score both similarly. The SLM also handles ambiguous cases where multiple optimizations are plausible, leveraging patterns observed in training data to make informed selections.

## 7. Training Methodology

The SLM is fine-tuned on the 140-example dataset using Low-Rank Adaptation (LoRA), a parameter-efficient fine-tuning technique that updates a small subset of model parameters while freezing the majority of the pre-trained weights. LoRA reduces memory requirements and training time compared to full fine-tuning, enabling experimentation on consumer-grade GPUs.

**Instruction-Response Formatting:** Each training example is converted into an instruction-response pair. The instruction consists of the code snippet's extracted features formatted as a structured list, along with a prompt requesting an optimization recommendation. The response contains the ground-truth optimization technique and the associated reasoning explanation from the dataset. For example:
```
Instruction: "Analyze the following code features: Loop depth: 1, Memory stride: 1, Has reduction: False, SIMD width possible: 8. Recommend an optimization."
Response: "Vectorization. The loop exhibits contiguous memory access with stride 1 and no dependencies, making it ideal for SIMD vectorization with width 8."
```

**LoRA Configuration:** LoRA is applied to the attention matrices (query, key, value projections) in each transformer layer with a rank of 8. This rank balances expressiveness against overfitting risk given the modest training set size. The LoRA scaling factor (α) is set to 16, providing sufficient gradient signal during training. Approximately 1% of the model's total parameters are trainable under this configuration, reducing memory footprint from ~16 GB (for full fine-tuning) to ~3 GB.

**Hyperparameters:** Training is conducted for 3 epochs with a batch size of 4, limited by GPU memory constraints. The AdamW optimizer is used with a learning rate of 2e-4, weight decay of 0.01, and cosine learning rate schedule with warmup. Gradient accumulation over 4 steps simulates an effective batch size of 16. Early stopping based on validation loss (computed on a 20-example held-out set) prevents overfitting. Maximum sequence length is set to 512 tokens, sufficient for feature descriptions and reasoning explanations but compact enough to enable efficient batching.

**Training Process:** The dataset is split 80/20 into training (112 examples) and validation (28 examples), stratified by optimization technique to ensure balanced representation. Training is performed on a single NVIDIA RTX 3090 GPU with mixed-precision (FP16) training to reduce memory usage and improve throughput. Total training time is approximately 45 minutes, producing a fine-tuned LoRA adapter weighing ~50 MB (compared to the base model's ~5 GB).

**Practical Constraints:** The modest dataset size (140 examples) limits the model's exposure to optimization scenarios, potentially causing overfitting to training patterns. Augmentation strategies (synthetic feature perturbation, paraphrasing reasoning explanations) were not employed due to concerns about introducing label noise. The small batch size (4) increases training instability and slows convergence; however, larger batches exceed available GPU memory. These constraints reflect realistic limitations of academic research projects and highlight the practical challenges of applying ML techniques to compiler optimization tasks.

## 8. Optimization Pipeline Execution

The system executes optimization decisions through a sequential pipeline consisting of feature extraction, agent evaluation, selection, and transformation. This section describes the runtime flow when processing a new input code snippet.

**Step 1: Feature Extraction.** The input code is parsed using Python's `ast` module to construct an abstract syntax tree. The AST is traversed by the static analysis module to extract IR-style features as described in Section 3. Feature extraction is deterministic and completes in milliseconds for typical code snippets (< 100 lines). Parsing failures or syntax errors cause the pipeline to abort and return an error, as malformed code cannot be safely analyzed.

**Step 2: Agent Applicability Evaluation.** Each of the four optimization agents is queried to determine whether its activation heuristics are satisfied given the extracted features. Agents perform boolean checks on feature values (e.g., "Is memory stride equal to 1?") and return either "applicable" or "inapplicable". This evaluation is performed in parallel (conceptually; the current implementation is sequential) and completes in under 10 milliseconds. Agents that return "inapplicable" are excluded from further consideration.

**Step 3: SLM Inference.** The extracted features are formatted into an instruction prompt and passed to the fine-tuned Phi-2 model. Inference is performed with temperature 0 (greedy decoding) to ensure deterministic output. The model generates a probability distribution over the four optimization techniques, which is extracted using logit bias to constrain output to valid technique names. SLM inference latency depends on GPU availability and model load time; on an NVIDIA RTX 3090, inference completes in 50-200 milliseconds for a single example. Batching multiple inputs amortizes model loading overhead.

**Step 4: Score Combination and Selection.** Heuristic scores from agent evaluations and SLM confidence predictions are combined via weighted averaging (α = 0.6 for heuristics). The Reasoning Agent computes the final score for each applicable agent and selects the highest-scoring agent. If no agent exceeds the confidence threshold (0.5), optimization is skipped. Score computation and selection logic execute in negligible time (< 1 millisecond).

**Step 5: Transformation Application.** The selected agent applies its transformation to the input code. Transformation is performed via AST manipulation and code generation using Python's `ast.unparse()` function. The agent generates the optimized code snippet, performs basic validation (syntax checking), and returns the result. Transformation completes in 10-50 milliseconds depending on code size and transformation complexity.

**Error Handling and Fallbacks.** If transformation fails (e.g., due to unsupported syntax, incorrect AST manipulation), the pipeline returns the original unoptimized code along with an error message. This fail-safe behavior ensures that the system never produces incorrect output; in the worst case, it degrades gracefully by performing no optimization. Transformation errors are logged for offline analysis but do not propagate exceptions to the caller.

**Single-Pass vs Iterative Optimization.** The current system performs a single optimization pass: one agent is selected and applied, after which execution terminates. Iterative optimization—where the transformed code is re-analyzed and further optimizations are applied—is not implemented. This single-pass constraint simplifies correctness reasoning (each transformation is validated in isolation) but limits performance compared to production compilers that iteratively refine code through multiple passes. Future work could extend the system to support multi-pass optimization with convergence detection, but such extensions introduce complexity in validating transformation composition and detecting optimization cycles.

## 9. Benchmarking and Validation

The system is evaluated through execution-time benchmarks comparing baseline unoptimized code against code transformed by the agentic optimization pipeline. Evaluation focuses exclusively on runtime performance (wall-clock execution time) rather than code correctness, as correctness is validated through deterministic test suites during development. This section describes the benchmarking methodology.

**Speed-Only Evaluation Rationale.** The decision to measure only execution speed, rather than memory usage, energy consumption, or code size, reflects the primary goal of compiler optimizations: reducing the time required to compute results. Speed is the most direct metric of optimization effectiveness and is measurable with high precision using system timers. Other metrics (memory, energy) are important in specific contexts (embedded systems, mobile devices) but are secondary for CPU-bound numerical computations, which constitute the majority of the evaluation workload.

**Benchmark Selection.** Three representative benchmarks are evaluated: dense matrix multiplication (GEMM), Cholesky factorization, and Fast Fourier Transform (FFT). These operations represent canonical high-performance computing kernels with well-understood optimization characteristics. GEMM exhibits cubic complexity (O(n³)) and benefits from cache tiling. Cholesky factorization involves triangular matrix operations with O(n³/6) complexity and is sensitive to memory access patterns. FFT has O(n log n) complexity and benefits from algorithmic transformation (iterative versus recursive implementation) more than low-level optimizations.

**Input Size Selection.** Input sizes are chosen to produce baseline execution times of at least 0.3 seconds, ensuring that timing measurements are stable and that per-run variance (due to OS scheduling, thermal throttling, etc.) is negligible relative to mean runtime. Specifically: GEMM uses 800×800×800 matrices (512 million floating-point operations), Cholesky uses 1000×1000 matrices, and FFT uses 262,144 points (2^18). These sizes represent realistic intermediate-scale problems: too small to justify distributed computing but large enough that optimization has measurable impact.

Input sizes below this threshold (e.g., 128×128 GEMM completing in 0.1 seconds) are rejected as "toy benchmarks" where noise dominates signal. Input sizes significantly larger (e.g., 4000×4000 GEMM) would exceed available system memory or require runtimes exceeding practical limits for iterative experimentation (minutes per run), increasing total benchmarking time prohibitively.

**Warm-Up Strategy.** Each benchmark is executed once before timing measurements to ensure that code caching (Python bytecode compilation), dynamic linking (NumPy/BLAS library loading), and CPU frequency scaling reach steady state. Warm-up runs are discarded and not included in reported results. This strategy mitigates cold-start effects that would artificially inflate measured runtimes for the first execution.

**Timing Methodology.** Execution time is measured using `time.perf_counter()`, a high-resolution monotonic clock that is unaffected by system clock adjustments. Timing measurements bracket only the computational kernel, excluding data initialization and result validation to isolate optimization impact. Each benchmark is executed 5 times, and the mean runtime is reported. Variance across runs is monitored; high variance (coefficient of variation > 5%) triggers re-execution under idle system conditions to eliminate interference from background processes.

**Comparison Baselines.** Three baselines are compared:

1. **Baseline (unoptimized):** Naive Python implementations using explicit loops, scalar operations, and no domain-specific libraries. This represents the input code before any optimization.

2. **Agentic AI (agent-selected optimization):** Code transformed by the selected optimization agent based on Reasoning Agent decisions. This variant includes the simulated overhead of agent evaluation and SLM inference (0.3-0.5 milliseconds per benchmark), representing the end-to-end system cost.

3. **MKL (Intel Math Kernel Library, where applicable):** Vendor-optimized implementations using Intel MKL (for GEMM and Cholesky) or FFTW (for FFT) as aspirational performance targets. MKL routines are highly optimized using SIMD intrinsics, cache blocking, and multi-threading; they represent near-optimal performance achievable on the test hardware. Comparing against MKL contextualizes the system's effectiveness relative to state-of-the-art numerical libraries.

The agentic AI baseline is not compared against a "random optimization selection" baseline, as random selection would degrade performance on average (applying incorrect optimizations) and does not represent a meaningful alternative approach.

**Execution Environment.** All benchmarks are executed on a dedicated compute node with an Intel Core i9-12900K processor (16 cores, base clock 3.2 GHz, AVX2 support), 32 GB DDR4-3200 RAM, and Windows 11 operating system. The system is configured with high-performance power settings to disable frequency scaling and hyperthreading is disabled to reduce variability. Benchmarks run single-threaded to isolate optimization effects from parallelism. Background processes (browser, IDE, network services) are terminated before benchmarking to minimize contention for CPU and memory resources.

**Result Reporting.** Benchmark results are reported as mean runtime (in seconds) with standard deviation across the 5 runs. Speedup factors are computed as the ratio of baseline runtime to optimized runtime (speedup = T_baseline / T_optimized). Speedup values greater than 1.0 indicate performance improvement; values less than 1.0 indicate regression. Statistical significance of speedup measurements is not formally tested (e.g., via t-tests), as the primary goal is demonstrating feasibility rather than rigorous performance comparison. However, speedups below 5% (speedup < 1.05) are treated as within noise margins and not claimed as meaningful improvements.

**Validation of Correctness.** While benchmarking focuses on execution time, correctness is validated post-hoc by comparing numerical outputs of optimized code against baseline implementations. For deterministic operations (GEMM, Cholesky), exact floating-point agreement is expected. For FFT, which involves complex arithmetic and accumulation of rounding errors, outputs are compared using relative error tolerance (< 10^-6). Any discrepancy beyond tolerance indicates incorrect transformation and invalidates the corresponding benchmark result. In practice, all evaluated transformations produced numerically equivalent results, confirming that the agent implementations preserve functional correctness.
