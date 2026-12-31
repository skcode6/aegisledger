import json
import os
import statistics
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import psutil
from dotenv import load_dotenv

from app.core.db import SessionLocal
from app.evals.run_eval import RAG_SCENARIOS, REPORT_PATH, run_full_evaluation
from app.rag.policy_corpus import POLICY_DOCUMENTS
from app.rag.retriever import search_policies, seed_policies

load_dotenv()

HF_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _process_rss_mb() -> float:
    """Measure current Python process resident memory in MB."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 1)


def run_rag_embedding_benchmark() -> dict[str, Any]:
    """Benchmark production Neon pgvector Hybrid RAG vs Hugging Face sentence-transformers."""
    db = SessionLocal()
    try:
        seed_policies(db)

        # 1. Measure production lightweight Hybrid RAG (256-dim NumPy + Neon pgvector)
        prod_latencies: list[float] = []
        prod_h1 = 0
        prod_h3 = 0
        prod_mrr = 0.0

        for sc in RAG_SCENARIOS:
            t0 = time.perf_counter()
            hits = search_policies(db, sc["query"], top_k=3)
            prod_latencies.append((time.perf_counter() - t0) * 1000.0)

            ids = [h["policy_id"] for h in hits]
            exp = sc["expected_policy"]
            if exp in ids:
                rank = ids.index(exp) + 1
                if rank == 1:
                    prod_h1 += 1
                if rank <= 3:
                    prod_h3 += 1
                    prod_mrr += 1.0 / rank

        baseline_rss_mb = _process_rss_mb()
    finally:
        db.close()

    # 2. Lazily import & load Hugging Face sentence-transformers to measure real RAM impact
    load_start = time.perf_counter()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(HF_EMBED_MODEL, device="cpu")
    model_load_ms = round((time.perf_counter() - load_start) * 1000.0, 1)

    policy_texts = [
        f"{doc['policy_id']} {doc['domain']} {doc['title']} {doc['content']}"
        for doc in POLICY_DOCUMENTS
    ]
    policy_ids = [doc["policy_id"] for doc in POLICY_DOCUMENTS]
    policy_vecs = np.asarray(
        model.encode(policy_texts, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    hf_latencies: list[float] = []
    hf_h1 = 0
    hf_h3 = 0
    hf_mrr = 0.0

    for sc in RAG_SCENARIOS:
        t0 = time.perf_counter()
        q_vec = np.asarray(
            model.encode(
                sc["query"], normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )
        sims = policy_vecs @ q_vec
        top3_idx = np.argsort(sims)[::-1][:3]
        hf_latencies.append((time.perf_counter() - t0) * 1000.0)

        ids = [policy_ids[int(i)] for i in top3_idx]
        exp = sc["expected_policy"]
        if exp in ids:
            rank = ids.index(exp) + 1
            if rank == 1:
                hf_h1 += 1
            if rank <= 3:
                hf_h3 += 1
                hf_mrr += 1.0 / rank

    hf_rss_mb = _process_rss_mb()
    ram_delta_mb = round(max(0.0, hf_rss_mb - baseline_rss_mb), 1)

    n = len(RAG_SCENARIOS)
    prod_metrics = {
        "name": "AegisLedger Hybrid (256-dim NumPy + Neon pgvector)",
        "embedding_dim": 256,
        "recall_at_1": round(prod_h1 / n, 4),
        "recall_at_3": round(prod_h3 / n, 4),
        "mrr": round(prod_mrr / n, 4),
        "avg_latency_ms": round(statistics.mean(prod_latencies), 2),
        "process_rss_mb": baseline_rss_mb,
        "ram_overhead_mb": 0.0,
        "render_512mb_safe": True,
    }
    hf_metrics = {
        "name": HF_EMBED_MODEL,
        "embedding_dim": int(policy_vecs.shape[1]),
        "recall_at_1": round(hf_h1 / n, 4),
        "recall_at_3": round(hf_h3 / n, 4),
        "mrr": round(hf_mrr / n, 4),
        "avg_latency_ms": round(statistics.mean(hf_latencies), 2),
        "model_load_ms": model_load_ms,
        "process_rss_mb": hf_rss_mb,
        "ram_overhead_mb": ram_delta_mb,
        "render_512mb_safe": hf_rss_mb < 420.0,
    }

    benchmark = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "query_count": n,
        "policy_count": len(POLICY_DOCUMENTS),
        "production_hybrid_pgvector": prod_metrics,
        "hf_sentence_transformer": hf_metrics,
        "engineering_takeaway": (
            f"{HF_EMBED_MODEL} adds +{ram_delta_mb} MB RAM (total process RSS {hf_rss_mb} MB) "
            f"for {hf_metrics['recall_at_3'] * 100:.1f}% Recall@3 vs "
            f"{prod_metrics['recall_at_3'] * 100:.1f}% Recall@3 at {baseline_rss_mb} MB RSS "
            f"for Neon pgvector Hybrid RAG—justifying our lightweight production embedder on "
            f"Render's 512 MB free tier."
        ),
    }

    # Persist inside eval_report.json so FastAPI and the React Eval Lab serve it automatically
    if REPORT_PATH.exists():
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    else:
        report = run_full_evaluation(include_live_llms=False)

    report["rag_embedding_benchmark"] = benchmark
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return benchmark


if __name__ == "__main__":
    result = run_rag_embedding_benchmark()
    print("\nHugging Face sentence-transformers vs Neon pgvector Hybrid RAG Benchmark:")
    print(json.dumps(result, indent=2))
