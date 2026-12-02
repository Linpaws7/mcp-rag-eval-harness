import json
import os
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import requests
from tabulate import tabulate

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = [
    "anthropic/claude-3.5-sonnet",
    "openai/gpt-4o-mini",
    "qwen/qwen-2.5-72b-instruct",
    "meta-llama/llama-3.1-8b-instruct",
]

# 20 deterministic multi-hop / single-hop queries with simulated retrieved context
QUERIES = [
    {
        "id": i,
        "question": f"Summarize the key root cause and mitigation for incident #{100 + i} from the retrieved logs.",
        "context_chunks": [
            f"[Doc {i}.{j}] Service-{j} experienced latency spike at 14:{10+j:02d} UTC due to connection pool exhaustion. Mitigation: increased max_connections to 200 and added circuit breaker."
            + (" " + " ".join(["extra_log_padding"] * 120))
            for j in range(8)
        ],
    }
    for i in range(20)
]


def call_openrouter(model: str, prompt: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")

    t0 = time.perf_counter()
    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 120,
                "temperature": 0.0,
            },
            timeout=timeout_s,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return {"success": False, "latency_ms": latency_ms, "tokens": 0, "error": f"http_{resp.status_code}"}
        data = resp.json()
        usage = data.get("usage", {})
        return {
            "success": True,
            "latency_ms": round(latency_ms, 2),
            "tokens": usage.get("total_tokens", 0),
            "error": None,
        }
    except requests.Timeout:
        return {"success": False, "latency_ms": timeout_s * 1000.0, "tokens": 0, "error": "timeout"}
    except Exception as e:
        return {"success": False, "latency_ms": (time.perf_counter() - t0) * 1000.0, "tokens": 0, "error": str(e)}


def run_eval() -> None:
    results = []
    summary_rows = []

    for model in MODELS:
        for strategy in ["baseline_unbounded", "budgeted_adaptive_mcp"]:
            latencies, tokens, successes = [], [], []
            for q in QUERIES:
                if strategy == "baseline_unbounded":
                    ctx = "\n".join(q["context_chunks"])  # all 8 chunks, full padding
                else:
                    # budgeted_adaptive_mcp: cap to top 3 chunks, truncate each to 250 chars
                    ctx = "\n".join(c[:250] for c in q["context_chunks"][:3])

                prompt = f"Context:\n{ctx}\n\nQuestion: {q['question']}\nAnswer concisely:"
                res = call_openrouter(model, prompt, timeout_s=15.0)
                successes.append(res["success"])
                latencies.append(res["latency_ms"])
                if res["success"]:
                    tokens.append(res["tokens"])

                results.append({"model": model, "strategy": strategy, "query_id": q["id"], **res})

            summary_rows.append([
                model.split("/")[-1],
                strategy,
                f"{np.mean(successes)*100:.1f}%",
                round(float(np.percentile(latencies, 95)), 1),
                round(float(np.mean(tokens)) if tokens else 0.0, 1),
            ])

    Path("results").mkdir(exist_ok=True)
    Path("results/live_eval_results.json").write_text(json.dumps(results, indent=2))

    print("\n=== Live Multi-Model MCP Evaluation (N=20 per model) ===\n")
    print(tabulate(summary_rows, headers=["Model", "Strategy", "Success %", "P95 (ms)", "Avg Tokens"], tablefmt="github"))


if __name__ == "__main__":
    run_eval()