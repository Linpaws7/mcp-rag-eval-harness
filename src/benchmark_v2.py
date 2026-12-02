import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from tabulate import tabulate


@dataclass
class QuerySample:
    query_id: int
    domain: str
    complexity: str
    expected_doc_ids: List[str]
    simulated_server_latency_ms: float
    transient_fault: bool


@dataclass
class RunMetrics:
    strategy: str
    total_queries: int
    success_rate: float
    success_ci_95: Tuple[float, float]
    recall_at_5: float
    recall_ci_95: Tuple[float, float]
    context_overflow_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_tokens_used: float
    tokens_ci_95: Tuple[float, float]
    failure_modes: Dict[str, int]


def bootstrap_ci(
    values: List[float], n_boot: int = 1000, seed: int = 42, scale: float = 1.0
) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float) * scale
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    low, high = np.percentile(means, [2.5, 97.5])
    return (round(float(low), 2), round(float(high), 2))


def generate_synthetic_workload(n: int = 500, seed: int = 42) -> List[QuerySample]:
    rng = random.Random(seed)
    domains = ["sec_filings", "api_docs", "incident_postmortems", "clinical_notes"]
    samples: List[QuerySample] = []

    for i in range(n):
        is_multi = rng.random() < 0.45
        base_ms = rng.lognormvariate(mu=4.4, sigma=0.65)
        if is_multi:
            base_ms *= 1.65

        samples.append(
            QuerySample(
                query_id=i,
                domain=rng.choice(domains),
                complexity="multi_hop" if is_multi else "single_hop",
                expected_doc_ids=[f"doc_{i}_a", f"doc_{i}_b"] if is_multi else [f"doc_{i}_a"],
                simulated_server_latency_ms=round(base_ms, 2),
                transient_fault=(rng.random() < 0.08),
            )
        )
    return samples


class MCPBenchmarkRunner:
    def __init__(self, max_context_tokens: int = 8192, hard_deadline_ms: float = 450.0):
        self.max_context_tokens = max_context_tokens
        self.hard_deadline_ms = hard_deadline_ms

    def _simulate_tool_call(
        self,
        sample: QuerySample,
        top_k: int,
        token_budget_per_doc: int,
        use_adaptive_fallback: bool,
        max_retries: int = 1,
    ) -> Dict[str, Any]:
        rng = random.Random(sample.query_id * 997)
        elapsed_ms = 0.0
        attempts = 0
        succeeded = False
        degraded_by_deadline = False

        while attempts <= max_retries:
            attempts += 1
            call_latency = sample.simulated_server_latency_ms * (0.6 if attempts > 1 else 1.0)
            elapsed_ms += call_latency

            if elapsed_ms > self.hard_deadline_ms and use_adaptive_fallback:
                top_k = min(top_k, 2)
                token_budget_per_doc = min(token_budget_per_doc, 320)
                degraded_by_deadline = True
                succeeded = True
                break

            if sample.transient_fault and attempts == 1:
                if max_retries == 0:
                    return {
                        "query_id": sample.query_id,
                        "domain": sample.domain,
                        "complexity": sample.complexity,
                        "success": False,
                        "failure_mode": "transient_fault_unrecovered",
                        "recall": 0.0,
                        "overflow": False,
                        "latency_ms": round(elapsed_ms, 2),
                        "tokens": 0,
                    }
                continue

            succeeded = True
            break

        if not succeeded:
            return {
                "query_id": sample.query_id,
                "domain": sample.domain,
                "complexity": sample.complexity,
                "success": False,
                "failure_mode": "retry_exhausted",
                "recall": 0.0,
                "overflow": False,
                "latency_ms": round(elapsed_ms, 2),
                "tokens": 0,
            }

        raw_doc_tokens = rng.randint(650, 1450)
        effective_doc_tokens = min(raw_doc_tokens, token_budget_per_doc)
        total_tokens = top_k * effective_doc_tokens

        overflow = total_tokens > self.max_context_tokens
        surviving_k = max(1, self.max_context_tokens // effective_doc_tokens) if overflow else top_k

        base_recall = 0.94 if surviving_k >= 5 else (0.86 if surviving_k >= 3 else 0.74)
        if sample.complexity == "multi_hop" and surviving_k < 3:
            base_recall -= 0.14

        failure_mode = "none"
        if overflow:
            failure_mode = "context_overflow"
        elif degraded_by_deadline:
            failure_mode = "deadline_degraded"

        return {
            "query_id": sample.query_id,
            "domain": sample.domain,
            "complexity": sample.complexity,
            "success": True,
            "failure_mode": failure_mode,
            "recall": round(max(0.0, min(1.0, base_recall)), 4),
            "overflow": overflow,
            "latency_ms": round(elapsed_ms, 2),
            "tokens": min(total_tokens, self.max_context_tokens) if overflow else total_tokens,
        }

    def evaluate_strategy(self, name: str, samples: List[QuerySample]) -> Tuple[RunMetrics, List[Dict[str, Any]]]:
        results = []
        for s in samples:
            if name == "baseline_unbounded":
                res = self._simulate_tool_call(
                    s, top_k=8, token_budget_per_doc=1500, use_adaptive_fallback=False, max_retries=0
                )
            elif name == "strict_timeout_only":
                res = self._simulate_tool_call(
                    s, top_k=5, token_budget_per_doc=900, use_adaptive_fallback=False, max_retries=0
                )
            elif name == "budgeted_adaptive_mcp":
                res = self._simulate_tool_call(
                    s, top_k=5, token_budget_per_doc=650, use_adaptive_fallback=True, max_retries=1
                )
            else:
                raise ValueError(f"Unknown strategy: {name}")
            res["strategy"] = name
            results.append(res)

        latencies = np.array([r["latency_ms"] for r in results])
        successes = [float(r["success"]) for r in results]
        recalls = [r["recall"] for r in results if r["success"]]
        overflows = [float(r["overflow"]) for r in results]
        tokens = [float(r["tokens"]) for r in results if r["success"]]

        failure_counts: Dict[str, int] = {}
        for r in results:
            fm = r["failure_mode"]
            if fm != "none":
                failure_counts[fm] = failure_counts.get(fm, 0) + 1

        metrics = RunMetrics(
            strategy=name,
            total_queries=len(samples),
            success_rate=round(float(np.mean(successes)) * 100, 2),
            success_ci_95=bootstrap_ci(successes, scale=100.0),
            recall_at_5=round(float(np.mean(recalls)) * 100, 2),
            recall_ci_95=bootstrap_ci(recalls, scale=100.0),
            context_overflow_rate=round(float(np.mean(overflows)) * 100, 2),
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
            p99_latency_ms=round(float(np.percentile(latencies, 99)), 2),
            avg_tokens_used=round(float(np.mean(tokens)), 1),
            tokens_ci_95=bootstrap_ci(tokens, scale=1.0),
            failure_modes=failure_counts,
        )
        return metrics, results


def main() -> None:
    workload = generate_synthetic_workload(n=500, seed=42)
    runner = MCPBenchmarkRunner(max_context_tokens=8192, hard_deadline_ms=450.0)

    strategies = ["baseline_unbounded", "strict_timeout_only", "budgeted_adaptive_mcp"]
    all_metrics: List[RunMetrics] = []
    all_rows: List[Dict[str, Any]] = []

    for s in strategies:
        m, rows = runner.evaluate_strategy(s, workload)
        all_metrics.append(m)
        all_rows.extend(rows)

    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark_summary_v2.json").write_text(
        json.dumps([asdict(m) for m in all_metrics], indent=2)
    )
    with Path("results/per_query_results.jsonl").open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")

    headers = [
        "Strategy",
        "Success % (95% CI)",
        "Recall@5 % (95% CI)",
        "Overflow %",
        "P95 (ms)",
        "Avg Tokens (95% CI)",
        "Failure Modes",
    ]
    rows = [
        [
            m.strategy,
            f"{m.success_rate:.2f}% {m.success_ci_95}",
            f"{m.recall_at_5:.2f}% {m.recall_ci_95}",
            f"{m.context_overflow_rate:.2f}%",
            m.p95_latency_ms,
            f"{m.avg_tokens_used:.1f} {m.tokens_ci_95}",
            json.dumps(m.failure_modes),
        ]
        for m in all_metrics
    ]
    print("\n=== MCP Tool-Augmented RAG Evaluation (N=500, 95% Bootstrap CI) ===\n")
    print(tabulate(rows, headers=headers, tablefmt="github"))


if __name__ == "__main__":
    main()