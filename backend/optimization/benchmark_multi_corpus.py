"""
Cross-Corpus Multi-Document Generalization Benchmark Module
Evaluates whether optimal parameter vectors discovered on the core benchmark
generalize to multi-page external academic course notes and research PDFs.
"""

import os
import sys
import json
import time

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils.pdf_extractor import extract_text_from_pdf
from optimization.evaluation import RetrievalEvaluator

def benchmark_cross_corpus():
    print("==========================================================")
    print("STARTING CROSS-CORPUS GENERALIZATION BENCHMARK")
    print("==========================================================")

    pdf_candidate = os.path.join(backend_dir, "uploads", "Module 1 notes for students.pdf")
    if not os.path.exists(pdf_candidate):
        pdf_candidate = os.path.join(backend_dir, "uploads", "AI Academic Assistant report.pdf")
        
    print(f"Loading external document: {os.path.basename(pdf_candidate)}")
    raw_text = extract_text_from_pdf(pdf_candidate)
    # Clean whitespace
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    cleaned_text = "\n".join(lines)
    
    # Cap to representative ~15,000 chars for rapid repeatable evaluation
    eval_text = cleaned_text[:18000] if len(cleaned_text) > 18000 else cleaned_text
    
    queries = [
        "What are the foundational principles and core concepts discussed in this document?",
        "Explain the key algorithms or architectural mechanisms described in detail.",
        "What evaluation metrics, benchmarks, or experimental methodologies are highlighted?",
        "What are the primary operational challenges, limitations, or failure modes identified?"
    ]
    
    print(f"Extracted Text Length: {len(eval_text)} characters, {len(eval_text.split())} words.")
    print(f"Number of Evaluation Queries: {len(queries)}")

    evaluator = RetrievalEvaluator(document_text=eval_text, queries=queries)
    
    # Baseline configuration
    baseline_cfg = {
        "chunk_size": 800,
        "chunk_overlap": 100,
        "top_k": 3,
        "similarity_threshold": 0.20,
        "context_token_budget": 3000
    }
    
    # PSO Optimized configuration
    pso_cfg = {
        "chunk_size": 200,
        "chunk_overlap": 20,
        "top_k": 1,
        "similarity_threshold": 0.51,
        "context_token_budget": 576
    }
    
    print("\n1. Evaluating Baseline Configuration...")
    base_res = evaluator.evaluate_candidate(**baseline_cfg)
    
    print("2. Evaluating PSO-Optimized Configuration...")
    pso_res = evaluator.evaluate_candidate(**pso_cfg)
    
    token_savings = round(((base_res["estimated_tokens"] - pso_res["estimated_tokens"]) / max(1, base_res["estimated_tokens"])) * 100.0, 1)
    quality_gain = round(((pso_res["retrieval_quality"] - base_res["retrieval_quality"]) / max(0.001, base_res["retrieval_quality"])) * 100.0, 1)

    results = {
        "corpus_name": os.path.basename(pdf_candidate),
        "total_characters": len(eval_text),
        "total_words": len(eval_text.split()),
        "queries_count": len(queries),
        "baseline": {
            "parameters": baseline_cfg,
            "metrics": base_res
        },
        "pso_optimized": {
            "parameters": pso_cfg,
            "metrics": pso_res
        },
        "comparison": {
            "retrieval_quality_gain_pct": quality_gain,
            "token_reduction_pct": token_savings,
            "baseline_tokens": base_res["estimated_tokens"],
            "pso_tokens": pso_res["estimated_tokens"],
            "baseline_quality": base_res["retrieval_quality"],
            "pso_quality": pso_res["retrieval_quality"]
        }
    }

    out_file = os.path.join(backend_dir, "multi_corpus_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n==========================================================")
    print("CROSS-CORPUS GENERALIZATION BENCHMARK COMPLETE")
    print(f"Baseline Quality: {base_res['retrieval_quality']:.4f} | Tokens: {base_res['estimated_tokens']}")
    print(f"PSO Quality:      {pso_res['retrieval_quality']:.4f} | Tokens: {pso_res['estimated_tokens']}")
    print(f"Quality Delta:    {'+' if quality_gain >= 0 else ''}{quality_gain}%")
    print(f"Token Savings:    {token_savings}%")
    print(f"Results saved to: {out_file}")
    print("==========================================================")

    return results

if __name__ == "__main__":
    benchmark_cross_corpus()
