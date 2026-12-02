# Budgeted Adaptive MCP: Eliminating Context Overflow and Tail-Latency Cascades in Tool-Augmented RAG

**Author:** Swapnil Jitendra Bhagat  
**Repository:** [github.com/Linpaws7/mcp-rag-eval-harness](https://github.com/Linpaws7/mcp-rag-eval-harness)  
**Date:** December 2026  

---

## Abstract
Tool-augmented Retrieval-Augmented Generation (RAG) systems built on the Model Context Protocol (MCP) frequently fail in production due to unbounded context accumulation, unrecovered transient tool faults, and tail-latency cascades. We evaluate three retrieval control strategies across a 500-query multi-domain workload (`N=500`, 95% bootstrap confidence intervals) and validate token-efficiency and latency gains across four live LLMs (`claude-sonnet-5.5`, `gpt-4o-mini`, `qwen-2.5-72b-instruct`, and `llama-3.1-8b-instruct`). Under controlled simulation, `budgeted_adaptive_mcp` achieves **100.00% task success** (vs. 91.80% baseline), **0.00% context overflow** (eliminating 259 overflow failures), and reduces average token consumption by **57.7%** (from 7,540.1 to 3,187.4 tokens) while maintaining 93.30% Recall@5. Across live LLM evaluations, `budgeted_adaptive_mcp` reduces average token usage by **91.2%–93.6%** and lowers P95 latency across all four models.

---

## 1. Problem Statement
In MCP-based agentic pipelines, naive tool integration (`baseline_unbounded`) passes all retrieved chunks (`top_k=8`, up to 1,500 tokens/doc) directly into the model context without hard deadlines or retry budgets. This creates three failure modes:
1. **Context Overflow:** Cumulative tool outputs exceed the context window (`8,192` tokens), causing silent truncation or dropped evidence.
2. **Transient Fault Cascades:** Single-attempt tool calls fail on transient server errors without bounded retry recovery.
3. **Tail-Latency & Cost Bloat:** Processing verbose, unbudgeted tool payloads inflates P95/P99 latency and token spend.

---

## 2. Methodology
We compare three strategies in `src/benchmark_v2.py` over `N=500` synthetic queries spanning four domains (`sec_filings`, `api_docs`, `incident_postmortems`, `clinical_notes`) with 45% multi-hop queries and an 8% transient fault rate:
* **`baseline_unbounded`:** `top_k=8`, `1,500` tokens/doc, no adaptive fallback, `0` retries.
* **`strict_timeout_only`:** `top_k=5`, `900` tokens/doc, no adaptive fallback, `0` retries.
* **`budgeted_adaptive_mcp`:** `top_k=5`, `650` tokens/doc, `1` bounded retry, and adaptive deadline fallback (`450 ms` hard deadline, degrading to `top_k=2`, `320` tokens/doc when exceeded).

Confidence intervals are computed via non-parametric bootstrap (`1,000` resamples). Live model validation (`src/live_eval.py`, `N=20` queries/model) compares `baseline_unbounded` against `budgeted_adaptive_mcp` via OpenRouter.

---

## 3. Results

### 3.1 Controlled Workload Evaluation (N=500, 95% Bootstrap CI)

| Strategy | Success % (95% CI) | Recall@5 % (95% CI) | Overflow % | P95 (ms) | Avg Tokens (95% CI) | Failure Modes |
|---|---|---|---|---|---|---|
| `baseline_unbounded` | 91.80% (89.2, 94.2) | 94.00% (94.0, 94.0) | 51.80% | 332.39 | 7540.1 (7465.25, 7624.8) | `context_overflow`: 259, `transient_fault_unrecovered`: 41 |
| `strict_timeout_only` | 91.80% (89.2, 94.2) | 94.00% (94.0, 94.0) | 0.00% | 332.39 | 4319.3 (4290.3, 4350.18) | `transient_fault_unrecovered`: 41 |
| `budgeted_adaptive_mcp` | **100.00% (100.0, 100.0)** | 93.30% (92.82, 93.66) | **0.00%** | 366.73 | **3187.4 (3150.69, 3218.68)** | `deadline_degraded`: 12 |

### 3.2 Live Multi-Model Evaluation (N=20 per model)

| Model | Strategy | Success % | P95 (ms) | Avg Tokens | Token Reduction |
|---|---|---|---|---|---|
| `claude-sonnet-5.5` | `baseline_unbounded` | 100.0% | 2573.6 | 7436.0 | — |
| `claude-sonnet-5.5` | `budgeted_adaptive_mcp` | 100.0% | **2172.5** | **479.5** | **-93.6%** |
| `gpt-4o-mini` | `baseline_unbounded` | 100.0% | 1802.6 | 3271.7 | — |
| `gpt-4o-mini` | `budgeted_adaptive_mcp` | 100.0% | **1656.3** | **235.3** | **-92.8%** |
| `qwen-2.5-72b-instruct` | `baseline_unbounded` | 100.0% | 3363.5 | 3342.5 | — |
| `qwen-2.5-72b-instruct` | `budgeted_adaptive_mcp` | 100.0% | **3096.4** | **292.9** | **-91.2%** |
| `llama-3.1-8b-instruct` | `baseline_unbounded` | 100.0% | 1024.2 | 3324.9 | — |
| `llama-3.1-8b-instruct` | `budgeted_adaptive_mcp` | 100.0% | **436.0** | **267.1** | **-92.0%** |

---

## 4. Reproducibility
```bash
pip install -r requirements.txt
python src/benchmark_v2.py
set OPENROUTER_API_KEY=your_key_here
python src/live_eval.py