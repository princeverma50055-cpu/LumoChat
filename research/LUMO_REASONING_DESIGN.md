# LUMO System-2 Cognitive & Meta-Reasoning Architecture

**Reference Implementation:** `services/ai-core/brain/`

## 1. Dual-Process Cognitive Routing
`CognitiveArchitectureManager` evaluates query complexity, structural code/math density, and constraint count to route every request into one of three regimes:
- **`system_1_fast`** ($\text{complexity} < 0.32$): Direct grounded synthesis for low-latency lookups.
- **`system_2_analytical`** ($0.32 \le \text{complexity} < 0.68$): Deductive-Abductive-Inductive Chain-of-Thought + deterministic AST/Logic verification.
- **`system_2_deep_tot`** ($\text{complexity} \ge 0.68$): Full **Tree-of-Thoughts (ToT) + Monte Carlo Tree Search (MCTS)** exploration.

## 2. Eleven-Stage System-2 Pipeline (`brain_engine.py`)
1. **Global Workspace Initialization**: Loads query, RAG chunks, and long-term memories with ACT-R activation pruning.
2. **Contextual Grounding (`contextual_reasoner.py`)**: Resolves anaphora/pronouns and extracts explicit/implicit domain invariants.
3. **DAG Task Planning (`planning_engine.py`)**: Topologically sorts execution waves via Kahn's algorithm.
4. **Tree-of-Thoughts MCTS (`deep_reasoning.py`)**: Selects branches maximizing $UCT = \frac{W_i}{N_i} + c\sqrt{\frac{\ln N}{N_i}}$.
5. **Multi-Criteria Decision Analysis (`decision_engine.py`)**: Ranks candidate strategies via **TOPSIS** across Accuracy ($0.40$), Safety ($0.25$), Constraint Fit ($0.25$), and Latency ($0.10$).
6. **Divide-and-Conquer Problem Solving (`problem_solver.py`)**.
7. **Adversarial Self-Reflection (`self_reflection.py`)**: Audits and strips `TODO`/placeholder anti-patterns and verifies constraint coverage.
8. **Symbolic Logic & Equation Verification (`logical_reasoner.py`)**: Evaluates embedded math via AST and flags predicate contradictions.
9. **Deterministic Answer Verification (`answer_verifier.py`)**: Parses Python/JSON blocks and verifies citation index bounds `[1..N]`.
10. **Epistemic & Aleatoric Uncertainty Quantification (`uncertainty_detector.py`)**.
11. **Temperature-Scaled Bayesian Confidence Calibration (`confidence_estimator.py`)**.
