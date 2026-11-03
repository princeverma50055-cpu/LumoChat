# LUMO Multi-Tier Neuro-Symbolic Memory Architecture

**Reference Implementation:** `services/ai-core/memory/`

## 1. Five Cognitive Memory Tiers
1. **Working Memory (`working_memory.py`)**: Baddeley-inspired 4,096-token attention buffer with pinned goal stack and overflow eviction.
2. **Episodic Memory (`episodic_memory.py`)**: Time-stamped autobiographical interaction ledger with automatic 30-minute temporal chapter segmentation.
3. **Semantic Memory (`semantic_memory.py`)**: Durable `<Subject, Predicate, Object>` factual propositions extracted from user interactions.
4. **Procedural Memory (`procedural_memory.py`)**: Reusable multi-step tool playbooks ranked by Bayesian Beta-Bernoulli posterior reliability $\frac{\alpha}{\alpha+\beta}$.
5. **Property Knowledge Graph (`knowledge_graph.py`)**: Relational entity graph queried via **Personalized PageRank (PPR)** random walks and 2-hop ego subgraphs.

## 2. Retention, Consolidation & Diversity Ranking
- **Ebbinghaus + ACT-R Decay (`memory_decay.py`)**: Combines exponential retention $R = e^{-t/S}$ with ACT-R power-law base activation $B_i = \ln \sum t_j^{-d}$ and spaced-repetition half-life expansion.
- **Bi-Temporal Conflict Resolution (`memory_conflict_resolver.py`)**: Supersedes outdated functional predicates (e.g., `owns_project`, `prefers_theme`) while preserving full historical lineage.
- **Maximal Marginal Relevance (`memory_ranking.py`)**: Selects memories maximizing $\lambda \cdot \text{Rel}(d_i, Q) - (1-\lambda)\max_{d_j \in S}\text{Sim}(d_i, d_j)$ ($\lambda=0.72$) to eliminate context redundancy.
