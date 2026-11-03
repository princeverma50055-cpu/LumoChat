# LUMO Scientific Evaluation & Statistical Benchmarking Framework

**Reference Implementation:** `services/ai-evaluation/`

## 1. Six Benchmark Pillars & Composite LUMO Quality Index
The `LumoMasterBenchmarkRunner` computes a weighted 100-point **Composite LUMO Quality Index**:
1. **System-2 Reasoning (`22%` — `reasoning_benchmark.py`)**: Difficulty-weighted deductive/counterfactual accuracy + Brier Score & Expected Calibration Error (ECE).
2. **Execution-Based Coding (`22%` — `coding_benchmark.py`)**: Unbiased combinatorial $\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$ unit test execution + AST McCabe Cyclomatic Complexity.
3. **Symbolic & Process Mathematics (`18%` — `mathematics_benchmark.py`)**: LaTeX `\boxed{}` extraction, multi-point polynomial equivalence, and Process-Reward Model (PRM) intermediate step recall.
4. **FActScore Factuality (`16%` — `factuality_evaluator.py`)**: Atomic proposition precision, reference nugget recall, and inline citation `[1..N]` attribution accuracy.
5. **Adversarial Hallucination Resistance (`12%` — `hallucination_benchmark.py`)**: False-premise refusal rate + SelfCheckGPT stochastic consistency.
6. **Indic & Global Multilingual (`10%` — `multilingual_benchmark.py`)**: ChrF++ ($n$-gram $F_\beta$) and Unicode block script purity across Hindi Devanagari, Hinglish, Tamil, and English.

## 2. Pairwise Arena & Statistical Release Gates
- **Bradley-Terry-Luce & Elo Arena (`model_comparator.py`)**: Fits maximum-likelihood skill parameters and identifies Cost-Latency-Quality Pareto-optimal checkpoints.
- **Welch's Two-Sample $t$-Test Gate (`regression_tester.py`)**: Automatically blocks any release where accuracy drops $>1.5\%$ or P95 latency rises $>15\%$ with $|t| > 1.96$.
