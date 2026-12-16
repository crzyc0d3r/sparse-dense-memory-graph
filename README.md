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

1. **Dual Semantic + Episodic-Associative Topic Graph**: Organizes episodic memory into topic basins $`m_i = \{\mathrm{summary}_i, e_i, \mathcal{C}_i, \mathrm{conf}_i\}`$ connected by symmetric degree-normalized semantic similarity $`W_{\mathrm{sem}}`$ and episodic-metadata associative links $`W_{\mathrm{assoc}}`$.
2. **Sparse Attractor (SA) Settling**: Propagates query-conditioned, threshold-sparsified topic activations across $`W_{\mathrm{sem}}`$ and $`W_{\mathrm{assoc}}`$ for $`T`$ recurrent steps to produce a settled topic posterior $`P_{\mathrm{att}}(i \mid q)`$.
3. **Sparse-to-Dense (S2D) Activation & Adaptive Fusion**: Expands the candidate chunk pool by uniting raw dense Top-$`k_{\mathrm{DR}}`$ chunks with chunks attached to the Top-$`k_{\mathrm{basin}}`$ activated basins, projects basin posteriors down to chunk-level support $`s^{\mathrm{s2d}}(c, q)`$, and combines standardized dense and sparse signals through a query- and chunk-conditioned sigmoid gate $`\mathrm{Gate}(f_{qc}) \in (0, 1)`$.
4. **Dense-to-Sparse (D2S) Feedback Calibration**: Aggregates chunk-level dense posteriors $`P_{\mathrm{dense}}(c \mid q)`$ back to source basins via uniform source normalization $`\rho_i(c)`$ to form $`D_i(q)`$, and updates the shared attractor adapter weights $`\phi`$ via reverse-mode backpropagation on $`\operatorname{KL}(P_{\mathrm{cal}}(\cdot \mid q) \,\Vert\, P_{\mathrm{att}}(\cdot \mid q))`$.

---

## Architecture & Bidirectional Data Flow

![Sparse and dense retrieval feed a shared candidate pool. Adaptive fusion ranks evidence, while offline calibration feeds dense probabilities back to the basin adapter.](docs/architecture.svg)

---

## Mathematical Formulation

### 1. Dual Topic Graph Construction

The $`K`$ topic basins $`\mathcal{M} = \{m_1, \dots, m_K\}`$ have embeddings $`e_i \in \mathbb{R}^d`$, evidence chunk sets $`\mathcal{C}_i`$, and confidence scores $`\mathrm{conf}_i \in [0, 1]`$.

**Semantic adjacency** keeps cosine similarities above the threshold and excludes self-links.

```math
A^{\mathrm{sem}}_{ij} =
\begin{cases}
\cos(e_i, e_j) & \text{if } i \ne j \text{ and } \cos(e_i, e_j) > \theta_{\mathrm{sem}}, \\[2pt]
0 & \text{otherwise}.
\end{cases}
```

**Associative adjacency** has $`A^{\mathrm{assoc}}_{ij} = A^{\mathrm{assoc}}_{ji} \ge 0`$ and $`A^{\mathrm{assoc}}_{ii} = 0`$. Weights come from shared session or episode IDs, temporal and causal session links (`prev_session`, `next_session`), shared entity or event tags, and explicit associative edges.

**Symmetric degree normalization** applies to each graph $`a \in \{\mathrm{sem}, \mathrm{assoc}\}`$. Let $`D_a`$ be the diagonal matrix of weighted degrees $`d_i^a = \sum_j A^a_{ij}`$. For isolated basins, set the corresponding entry of $`D_a^{-1/2}`$ to zero.

```math
W_a = D_a^{-1/2} A^a D_a^{-1/2},
\qquad W_a = W_a^\top,
\qquad (W_a)_{ii} = 0.
```

### 2. Sparse Attractor Settling

For a query embedding $`e_q \in \mathbb{R}^d`$, the cue logits initialize the basin distribution.

```math
\ell_i^0 = \frac{e_q^\top e_i}{\sqrt{d}},
\qquad
p^{(0)} = \operatorname{softmax}\!\left(\frac{\ell^0}{\tau_{\mathrm{topic}}}\right).
```

The shared adapter $`f_\phi`$ takes the feature vector

```math
z_i(q) = \left[
\ell_i^0,\ \sigma(\ell_i^0),\ \mathrm{conf}_i,
\frac{d_i^{\mathrm{sem}}}{1+d_i^{\mathrm{sem}}},
\frac{d_i^{\mathrm{assoc}}}{1+d_i^{\mathrm{assoc}}},\ 1
\right]^\top
```

and returns reliability $`r_i \in (0,1)`$, gains $`g_i^{\mathrm{sem}}, g_i^{\mathrm{assoc}} \ge 0`$, and a sparsity threshold $`\theta_i \ge 0`$. The two graphs contribute to a symmetric coupling between basins.

```math
B_{ij}(q) =
\sum_{a \in \{\mathrm{sem}, \mathrm{assoc}\}}
\eta_a (r_i g_i^a) (W_a)_{ij} (r_j g_j^a).
```

At each step $`t = 0, \dots, T-1`$, threshold the current distribution.

```math
\tilde{p}^{(t)}_j = \max\!\left(0,\, p^{(t)}_j - \theta_j\right).
```

If $`\sum_j \tilde{p}^{(t)}_j \le 10^{-12}`$, use $`\tilde{p}^{(t)} = p^{(t)}`$ for this step. Then update the logits and distribution.

```math
\begin{aligned}
u^{(t)}_i &= \beta r_i \ell_i^0
  + \sum_{j=1}^K B_{ij}(q)\!\left(\tilde{p}^{(t)}_i + \tilde{p}^{(t)}_j\right) - \theta_i, \\[6pt]
p^{(t+1)} &= (1-\lambda)p^{(t)}
  + \lambda\,\operatorname{softmax}\!\left(\frac{u^{(t)}}{\tau_{\mathrm{topic}}}\right).
\end{aligned}
```

After $`T`$ steps, the topic posterior is $`P_{\mathrm{att}}(i \mid q) = p^{(T)}_i`$.

### 3. Candidate Union, Sparse-to-Dense Activation & Adaptive Gate

The candidate pool $`\mathcal{C}_q`$ combines the highest-scoring dense matches with all chunks from the top basins $`\mathcal{B}_q`$.

```math
\begin{aligned}
\mathrm{DR}_{\mathrm{raw}}(c, q) &= \frac{e_q^\top e_c}{\sqrt{d}}, \\[6pt]
\mathcal{B}_q &= \operatorname{TopK}\!\left(P_{\mathrm{att}}(\cdot \mid q), k_{\mathrm{basin}}\right), \\[6pt]
\mathcal{C}_q &= \operatorname{TopK}\!\left(\mathrm{DR}_{\mathrm{raw}}(\cdot, q), k_{\mathrm{DR}}\right)
  \cup \bigcup_{i \in \mathcal{B}_q} \mathcal{C}_i.
\end{aligned}
```

For each $`c \in \mathcal{C}_q`$, let $`\mathrm{src}(c) = \{i \mid c \in \mathcal{C}_i\}`$ be its source basins. Sum their direct posterior mass $`M_{\mathrm{dir}}`$ and the mass they receive from associative neighbors $`M_{\mathrm{assoc}}`$.

```math
\begin{aligned}
M_{\mathrm{dir}} &= \sum_{i \in \mathrm{src}(c)} P_{\mathrm{att}}(i \mid q), \\[6pt]
M_{\mathrm{assoc}} &= \sum_{i \in \mathrm{src}(c)} \sum_{j=1}^K
  (W_{\mathrm{assoc}})_{ij}\, P_{\mathrm{att}}(j \mid q).
\end{aligned}
```

The sparse score mixes direct support, associative support, and chunk–basin coherence.

```math
\begin{aligned}
\psi_{\mathrm{dir}}(c, q) &= \log(\varepsilon + M_{\mathrm{dir}}), \\[4pt]
\psi_{\mathrm{assoc}}(c, q) &= \log(\varepsilon + M_{\mathrm{dir}} + 0.65\,M_{\mathrm{assoc}}), \\[4pt]
\psi_{\mathrm{coh}}(c) &= \frac{1}{|\mathrm{src}(c)|}
  \sum_{i \in \mathrm{src}(c)} \cos(e_c, e_i).
\end{aligned}
```

Standardize the dense scores and the weighted sparse mixture across $`\mathcal{C}_q`$ to obtain $`\mathrm{DR}(c, q)`$ and $`s^{\mathrm{s2d}}(c, q)`$. A sigmoid gate sets the mixing weight for each query and chunk.

```math
\begin{aligned}
\alpha_g &= \operatorname{Gate}(f_{qc}) = \sigma(w_g^\top f_{qc} + b_g) \in (0,1), \\[4pt]
\operatorname{score}(c \mid q) &= (1-\alpha_g)\,\mathrm{DR}(c, q) + \alpha_g\,s^{\mathrm{s2d}}(c, q).
\end{aligned}
```

For a single candidate, the final weighted sum uses the two raw scores.

### 4. Dense-to-Sparse Feedback Calibration

For a nonempty candidate pool, normalize the raw dense scores across chunks.

```math
P_{\mathrm{dense}}(c \mid q) =
\operatorname{softmax}_{c \in \mathcal{C}_q}\!\left(
  \frac{\mathrm{DR}_{\mathrm{raw}}(c, q)}{\tau_{\mathrm{dense}}}
\right).
```

Split each chunk's probability equally among its source basins and sum the contributions to each basin.

```math
\begin{aligned}
\rho_i(c) &= \frac{\mathbb{I}[i \in \mathrm{src}(c)]}{|\mathrm{src}(c)|}, \\[6pt]
D_i(q) &= \sum_{c \in \mathcal{C}_q} \rho_i(c)\, P_{\mathrm{dense}}(c \mid q),
\qquad \sum_{i=1}^K D_i(q) = 1.
\end{aligned}
```

By default, the calibration target is $`P_{\mathrm{cal}}(i \mid q) = D_i(q)`$. When gold chunks are supplied, the target mixes this feedback with a uniform distribution over the basins containing those chunks.

Offline calibration updates $`\phi`$ by minimizing the KL divergence

```math
\operatorname{KL}\!\left(
  P_{\mathrm{cal}}(\cdot \mid q) \,\Vert\, P_{\mathrm{att}}(\cdot \mid q; \phi)
\right)
```

using analytical backpropagation through all $`T`$ settling steps and a backtracking Armijo line search.

---

## CODE MAP

- `sparse_dense_memory/__init__.py` — Public package exports for models, embedder, dual graph, attractor, retriever, benchmark, and LLM adapter.
- `sparse_dense_memory/__main__.py` — Module entry point enabling `python -m sparse_dense_memory`.
- `sparse_dense_memory/models.py` — Frozen `Chunk` and `TopicBasin` dataclasses with defensive deep-immutable metadata and numerically stable math helpers.
- `sparse_dense_memory/embeddings.py` — `DeterministicEmbedder` providing SHA-256 multi-scale unigram, bigram, and character 4-gram L2-normalized embeddings.
- `sparse_dense_memory/graph.py` — `TopicGraph` (`MemoryBank`) constructing symmetric degree-normalized $`W_{\mathrm{sem}}`$ and episodic-metadata $`W_{\mathrm{assoc}}`$ plus multi-basin $`\rho_i(c)`$ weights.
- `sparse_dense_memory/attractor.py` — `SparseAttractor` and `AdapterParameters` implementing $`T`$-step thresholded recurrent settling and exact reverse-mode analytical KL gradients.
- `sparse_dense_memory/fusion.py` — `SparseDenseRetriever` implementing candidate union $`\mathcal{C}_q`$, sparse-to-dense activation, sigmoid fusion gate, $`D_i(q)`$ feedback, and offline KL calibration trainer.
- `sparse_dense_memory/llm_adapter.py` — `MemoryLLMAdapter` supporting optional `OPENAI_API_KEY` (`gpt-4o-mini`) and `ANTHROPIC_API_KEY` (`claude-3-5-sonnet-latest`) HTTP synthesis with deterministic zero-network offline extractive fallback.
- `sparse_dense_memory/benchmark.py` — `build_multihop_benchmark` 6-basin multi-hop episodic benchmark fixture plus `recall_at_k` and `ndcg_at_k` retrieval metrics.
- `sparse_dense_memory/cli.py` — Command-line runner with strict flag validation, human-readable comparison output, and `--json` reporting.
- `tests/__init__.py` — Test package marker for `unittest` discovery.
- `tests/test_models_and_graph.py` — Unit tests for input validation, caller-mutation immutability, multi-basin $`\rho_i(c)`$ normalization, graph symmetry, zero diagonals, and isolated nodes.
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
