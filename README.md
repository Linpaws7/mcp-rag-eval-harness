# MCP Tool-Augmented RAG Evaluation Harness

A reproducible systems benchmark evaluating failure modes, tail latency, and context-window saturation across **Model Context Protocol (MCP)** tool-calling RAG pipelines (`N = 500` single-hop and multi-hop queries).

## Problem Statement

Production MCP tool-augmented RAG agents frequently degrade under bursty multi-document retrieval and heavy-tailed server latency:
1. **Silent Context-Window Saturation:** Unbounded tool responses (`top_k=8`, up to `1,500` tokens/chunk) exceed an `8,192`-token context window on **51.80%** of queries, truncating tail chunks where multi-hop evidence lives.
2. **Transient Error Cascades:** Single-shot MCP tool calls fail immediately (`91.80%` success rate) on transient network/server faults (`8%` injection rate).
3. **Latency vs. Recall Trade-off:** Hard timeouts protect latency budgets but drop requests during heavy-tailed multi-hop retrieval spikes.

## Benchmark Results (`N = 500` Queries, `8,192` Max Context Tokens, `450 ms` Deadline)

| Strategy | Success % | Recall@5 % | Ctx Overflow % | P50 (ms) | P95 (ms) | P99 (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_unbounded` | 91.80% | 94.00% | 51.80% | 104.19 | 332.39 | 541.54 | 7540.1 |
| `strict_timeout_only` | 91.80% | 94.00% | 0.00% | 104.19 | 332.39 | 541.54 | 4319.3 |
| `budgeted_adaptive_mcp` | **100.00%** | **93.30%** | **0.00%** | **107.66** | **366.73** | **553.07** | **3187.4** |

### Key Findings
- **Zero Context Overflows:** Per-chunk token budgeting (`650` tokens/doc, `top_k=5`) eliminates `51.80%` context overflow rate completely (`0.00%`).
- **57.7% Token Reduction:** Average context footprint drops from `7,540.1` to `3,187.4` tokens per turn while retaining `93.30%` Recall@5 (`-0.70%` delta vs. unbounded).
- **100% Fault Recovery:** Bounded single-retry + deadline-aware adaptive degradation (`top_k=2`, `320`-token summaries when exceeding `450 ms`) eliminates transient drop-offs without blowing up tail latency (`P95 = 366.73 ms`).

## Quickstart

```bash
git clone [https://github.com/Linpaws7/mcp-rag-eval-harness.git](https://github.com/Linpaws7/mcp-rag-eval-harness.git)
cd mcp-rag-eval-harness
pip install -r requirements.txt
python src/benchmark.py
