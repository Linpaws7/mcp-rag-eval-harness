# MCP Tool-Augmented RAG Evaluation Harness

Empirical evaluation of **Budgeted Adaptive MCP** vs. unbounded and strict-timeout retrieval strategies across a controlled `N=500` fault-injection simulation (95% bootstrap CIs) and live multi-model telemetry (`claude-sonnet-5.5`, `gpt-4o-mini`, `qwen-2.5-72b-instruct`, `llama-3.1-8b-instruct`).

## Key Findings
* **Controlled Simulation (`N=500`, 95% Bootstrap CI):** `budgeted_adaptive_mcp` achieved **100.00% task success** (vs. 91.80% baseline), **0.00% context overflow** (eliminating 259 overflow failures), and cut average token usage by **57.7%**.
* **Live Multi-Model Telemetry (`N=20` per model):** Enforcing per-chunk token budgets reduced average token consumption by **91.2%–93.6%** and lowered P95 latency across all four models while maintaining **100.0% completion**.

See **[REPORT.md](REPORT.md)** for the full methodology, failure-mode taxonomy, and results tables.

## Quickstart
```bash
pip install -r requirements.txt
python src/benchmark_v2.py

# Live multi-model evaluation (OpenRouter)
set OPENROUTER_API_KEY=your_key_here
python src/live_eval.py