# sparse-dense-memory-graph

**Bidirectional Sparse-Dense Memory Self-Organization for LLM Agents**

A standalone, zero-dependency Python 3.11+ implementation of bidirectional hippocampal–neocortical agent memory retrieval and offline calibration, based on:

- **Paper**: *Nomi-Mem: Hippocampus–neocortex-inspired Sparse–Dense Memory Self-Organization for LLM Agents*  
  - Abstract: <https://arxiv.org/abs/2612.06375>  
  - HTML Specification: <https://arxiv.org/html/2612.06375v1>

---

## Problem Overview

Long-horizon LLM agent memory systems commonly separate coarse associative topic indexing from fine-grained evidence chunk retrieval. When multi-hop answers span distant conversation sessions expressed with non-overlapping surface vocabulary, raw dense chunk similarity misses critical associative bridge chunks, while graph-only topic traversal dilutes local chunk precision.

`sparse-dense-memory-graph` closes this loop bidirectionally:

1. **Dual Semantic + Episodic-Associative Topic Graph**: Organizes episodic memory into topic basins $m_i = \{\mathrm{summary}_i, e_i, \mathcal{C}_i, \mathrm{conf}_i\}$ connected by symmetric degree-normalized semantic similarity $W_{\mathrm{sem}}$ and episodic-metadata associative links $W_{\mathrm{assoc}}$.
2. **Sparse Attractor (SA) Settling**: Propagates query-conditioned, threshold-sparsified topic activations across $W_{\mathrm{sem}}$ and $W_{\mathrm{assoc}}$ for $T$ recurrent steps to produce a settled topic posterior $P_{\mathrm{att}}(i \mid q)$.
3. **Sparse-to-Dense (S2D) Activation & Adaptive Fusion**: Expands the candidate chunk pool by uniting raw dense Top-$k_{\mathrm{DR}}$ chunks with chunks attached to the Top-$k_{\mathrm{basin}}$ activated basins, projects basin posteriors down to chunk-level support $s^{\mathrm{s2d}}(c, q)$, and combines standardized dense and sparse signals through a query- and chunk-conditioned sigmoid gate $\mathrm{Gate}(f_{qc}) \in (0, 1)$.
4. **Dense-to-Sparse (D2S) Feedback Calibration**: Aggregates chunk-level dense posteriors $P_{\mathrm{dense}}(c \mid q)$ back to source basins via uniform source normalization $\rho_i(c)$ to form $D_i(q)$, and updates the shared attractor adapter weights $\phi$ via exact analytical reverse-mode backpropagation on $\mathrm{KL}(D(\cdot \mid q) \,\|\, P_{\mathrm{att}}(\cdot \mid q))$.

---

## Architecture & Bidirectional Data Flow

```mermaid
flowchart LR
    Q["Query Embedding e_q"] --> L0["Initial Cue Logits ell^0 and Prior p^0"]
    Q --> DR["Raw Dense Chunk Scorer DR_raw(c, q)"]

    subgraph Graph["Dual Normalized Topic Graph"]
        WSEM["Semantic Adjacency W_sem"]
        WASSOC["Episodic Associative Adjacency W_assoc"]
    end

    L0 --> CTRL["Basin Adapter Controls r_i, g_sem, g_assoc, theta_i"]
    Graph --> SA["Recurrent Sparse Attractor Settling (T steps)"]
    CTRL --> SA
    SA --> PATT["Topic Posterior P_att(i | q)"]

    DR --> POOL["Candidate Chunk Union C_q"]
    PATT --> POOL
    POOL --> S2D["Sparse-to-Dense Activation s^s2d(c, q)"]
    PATT --> S2D
    WASSOC --> S2D

    POOL --> GATE["Adaptive Sigmoid Fusion Gate in (0, 1)"]
    S2D --> GATE
    GATE --> RANK["Ranked Evidence Chunks & QA Synthesis"]

    POOL --> PDENSE["Chunk Dense Posterior P_dense(c | q)"]
    PDENSE --> D2S["Uniform Source Aggregation D_i(q)"]
    D2S -. "Offline KL(D || P_att) Analytical Gradients" .-> CTRL
```

---

## Mathematical Formulation

### 1. Dual Topic Graph Construction
Given $K$ topic basins $\mathcal{M} = \{m_1, \dots, m_K\}$ with embeddings $e_i \in \mathbb{R}^d$, evidence chunk sets $\mathcal{C}_i$, and confidence scores $\mathrm{conf}_i \in [0, 1]$:

- **Semantic adjacency**: $A^{\mathrm{sem}}_{ij} = \max(0, \cos(e_i, e_j) \cdot \mathbb{I}[\cos(e_i, e_j) > \theta_{\mathrm{sem}}])$ for $i \neq j$, $A^{\mathrm{sem}}_{ii} = 0$.
- **Associative adjacency**: $A^{\mathrm{assoc}}_{ij} \ge 0$ for $i \neq j$ ($A^{\mathrm{assoc}}_{ii} = 0$) derived symmetrically from shared episodic session/episode IDs, temporal/causal session links (`prev_session`, `next_session`), shared entity/event tags, and explicit associative edges.
- **Symmetric degree normalization** (with safe zero-degree isolation):
  $$W_{\bullet} = D_{\bullet}^{-1/2} A^{\bullet} D_{\bullet}^{-1/2}, \qquad (W_{\bullet})_{ii} = 0, \quad (W_{\bullet})_{ij} = (W_{\bullet})_{ji}, \quad \bullet \in \{\mathrm{sem}, \mathrm{assoc}\}.$$

### 2. Sparse Attractor Settling
For query embedding $e_q \in \mathbb{R}^d$, cue logits $\ell_i^0 = \frac{e_q^\top e_i}{\sqrt{d}}$ initialize $p^0 = \mathrm{softmax}(\ell^0 / \tau_{\mathrm{topic}})$. A shared adapter $f_\phi$ maps basin features $z_i(q) = [\ell_i^0, \sigma(\ell_i^0), \mathrm{conf}_i, \frac{d_i^{\mathrm{sem}}}{1+d_i^{\mathrm{sem}}}, \frac{d_i^{\mathrm{assoc}}}{1+d_i^{\mathrm{assoc}}}, 1]^\top$ to reliability $r_i \in (0, 1)$, semantic gain $g_i^{\mathrm{sem}} \ge 0$, associative gain $g_i^{\mathrm{assoc}} \ge 0$, and sparsity threshold $\theta_i \ge 0$.

Using bilateral symmetric coupling $B_{ij}(q) = \eta_{\mathrm{sem}}(r_i g_i^{\mathrm{sem}})(W_{\mathrm{sem}})_{ij}(r_j g_j^{\mathrm{sem}}) + \eta_{\mathrm{assoc}}(r_i g_i^{\mathrm{assoc}})(W_{\mathrm{assoc}})_{ij}(r_j g_j^{\mathrm{assoc}})$, each recurrent step $t = 0, \dots, T-1$ computes:

$$\tilde{p}^{(t)}_j = \max\!\left(0,\, p^{(t)}_j - \theta_j\right), \qquad u^{(t)}_i = \beta r_i \ell_i^0 + \sum_{j=1}^K B_{ij}(q)\!\left(\tilde{p}^{(t)}_i + \tilde{p}^{(t)}_j\right) - \theta_i$$

$$p^{(t+1)} = (1 - \lambda)p^{(t)} + \lambda\,\mathrm{softmax}\!\left(\frac{u^{(t)}}{\tau_{\mathrm{topic}}}\right), \qquad P_{\mathrm{att}}(i \mid q) = p^{(T)}_i.$$

### 3. Candidate Union, Sparse-to-Dense Activation & Adaptive Gate
The candidate chunk pool unites dense surface matches and attractor-indexed topic chunks:

$$\mathcal{C}_q = \mathrm{TopK}\!\left(\mathrm{DR}_{\mathrm{raw}}(\cdot, q), k_{\mathrm{DR}}\right) \cup \bigcup_{i \in \mathrm{TopK}(P_{\mathrm{att}}(\cdot \mid q), k_{\mathrm{basin}})} \mathcal{C}_i, \qquad \mathrm{DR}_{\mathrm{raw}}(c, q) = \frac{e_q^\top e_c}{\sqrt{d}}.$$

For each $c \in \mathcal{C}_q$ with source basin set $\mathrm{src}(c) = \{i : c \in \mathcal{C}_i\}$, direct support $\psi_{\mathrm{dir}}(c, q) = \log(\varepsilon + \sum_{i \in \mathrm{src}(c)} P_{\mathrm{att}}(i \mid q))$, unified normalized associative support $\psi_{\mathrm{assoc}}(c, q) = \log(\varepsilon + \sum_{i \in \mathrm{src}(c)} P_{\mathrm{att}}(i \mid q) + 0.65\sum_{i \in \mathrm{src}(c)} \sum_j (W_{\mathrm{assoc}})_{ij} P_{\mathrm{att}}(j \mid q))$, and chunk-basin coherence $\psi_{\mathrm{coh}}(c)$ are mixed and z-score standardized across $\mathcal{C}_q$ into $s^{\mathrm{s2d}}(c, q)$, then fused with standardized $\mathrm{DR}(c, q)$ via $\alpha_g = \mathrm{Gate}(f_{qc}) = \sigma(w_g^\top f_{qc} + b_g) \in (0, 1)$:

$$\mathrm{score}(c \mid q) = (1 - \alpha_g)\,\mathrm{DR}(c, q) + \alpha_g\, s^{\mathrm{s2d}}(c, q).$$

### 4. Dense-to-Sparse Feedback Calibration
Dense chunk posteriors $P_{\mathrm{dense}}(c \mid q) = \mathrm{softmax}_{c \in \mathcal{C}_q}(\mathrm{DR}_{\mathrm{raw}}(c, q) / \tau_{\mathrm{dense}})$ are aggregated back to topic basins via exact uniform source normalization:

$$D_i(q) = \sum_{c \in \mathcal{C}_q} \rho_i(c)\, P_{\mathrm{dense}}(c \mid q), \qquad \rho_i(c) = \frac{\mathbb{I}[c \in \mathcal{C}_i]}{\sum_{j=1}^K \mathbb{I}[c \in \mathcal{C}_j]}, \qquad \sum_{i=1}^K D_i(q) = 1.$$

Offline calibration updates $\phi$ by minimizing $\mathrm{KL}(P_{\mathrm{cal}}(\cdot \mid q) \,\|\, P_{\mathrm{att}}(\cdot \mid q; \phi))$ via exact analytical backpropagation through all $T$ settling steps with backtracking Armijo line search.

---

## CODE MAP

- `sparse_dense_memory/__init__.py` — Public package exports for models, embedder, dual graph, attractor, retriever, benchmark, and LLM adapter.
- `sparse_dense_memory/__main__.py` — Module entry point enabling `python -m sparse_dense_memory`.
- `sparse_dense_memory/models.py` — Frozen `Chunk` and `TopicBasin` dataclasses with defensive deep-immutable metadata and numerically stable math helpers.
- `sparse_dense_memory/embeddings.py` — `DeterministicEmbedder` providing SHA-256 multi-scale unigram, bigram, and character 4-gram L2-normalized embeddings.
- `sparse_dense_memory/graph.py` — `TopicGraph` (`MemoryBank`) constructing symmetric degree-normalized $W_{\mathrm{sem}}$ and episodic-metadata $W_{\mathrm{assoc}}$ plus multi-basin $\rho_i(c)$ weights.
- `sparse_dense_memory/attractor.py` — `SparseAttractor` and `AdapterParameters` implementing $T$-step thresholded recurrent settling and exact reverse-mode analytical KL gradients.
- `sparse_dense_memory/fusion.py` — `SparseDenseRetriever` implementing candidate union $\mathcal{C}_q$, sparse-to-dense activation, sigmoid fusion gate, $D_i(q)$ feedback, and offline KL calibration trainer.
- `sparse_dense_memory/llm_adapter.py` — `MemoryLLMAdapter` supporting optional `OPENAI_API_KEY` (`gpt-4o-mini`) and `ANTHROPIC_API_KEY` (`claude-3-5-sonnet-latest`) HTTP synthesis with deterministic zero-network offline extractive fallback.
- `sparse_dense_memory/benchmark.py` — `build_multihop_benchmark` 6-basin multi-hop episodic benchmark fixture plus `recall_at_k` and `ndcg_at_k` retrieval metrics.
- `sparse_dense_memory/cli.py` — Command-line runner with strict flag validation, human-readable comparison output, and `--json` reporting.
- `tests/__init__.py` — Test package marker for `unittest` discovery.
- `tests/test_models_and_graph.py` — Unit tests for input validation, caller-mutation immutability, multi-basin $\rho_i(c)$ normalization, graph symmetry, zero diagonals, and isolated nodes.
- `tests/test_attractor_and_fusion.py` — Unit tests for controlled 4-D geometric associative bridge retrieval, 6-basin natural-language Recall@3/NDCG@3 gains, simplex/gate invariants, and settling convergence.
- `tests/test_calibration_and_cli.py` — Unit tests verifying analytical gradients against central finite differences, monotonic D2S KL calibration, zero-network offline LLM fallback, `PYTHONHASHSEED` determinism, and CLI execution.

---

## Run & Test Instructions

Requires **Python 3.11+** standard library only (zero third-party packages).

### 1. Run the Multi-Hop Associative Memory Demo (Offline Default)
```bash
python -m sparse_dense_memory
```

### 2. Emit Structured JSON Evaluation Output
```bash
python -m sparse_dense_memory --json
```

### 3. Customize Settling Steps, Candidate Pool Sizes, and Calibration Epochs
```bash
python -m sparse_dense_memory --steps 5 --k-dr 3 --k-basin 2 --calibrate-epochs 12
```

### 4. Optional Live LLM Synthesis
By default, when neither `OPENAI_API_KEY` nor `ANTHROPIC_API_KEY` is set, the package performs zero network calls and uses its deterministic extractive synthesizer. To enable live synthesis (or pass `--offline` to force extractive mode at any time):

```bash
# OpenAI (gpt-4o-mini)
OPENAI_API_KEY="sk-..." python -m sparse_dense_memory

# Anthropic (claude-3-5-sonnet-latest)
ANTHROPIC_API_KEY="sk-ant-..." python -m sparse_dense_memory
```

### 5. Run the Full Unit Test Suite
```bash
python -m unittest discover -s tests -v
```
