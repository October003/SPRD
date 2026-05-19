"""Efficiency Comparison: LLM direct extraction vs distilled small models.

Compares:
- Inference speed (samples/sec)
- GPU memory usage
- F1 performance
- API cost estimation

Usage:
    python -m src.baselines.efficiency_comparison --model_paths output_t5_base_tuned/final output_qwen7b_contrastive/final
"""

import os
import sys
import json
import argparse
import logging
import time
from typing import List, Dict

import torch

_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, "src"))

from src.baselines.data_utils import load_json
from src.evaluate import evaluate_model

logger = logging.getLogger(__name__)


def measure_gpu_memory():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def benchmark_model(model_path: str, test_data: List[Dict], model_type: str = "seq2seq",
                    batch_size: int = 16, pipeline_re: bool = True) -> Dict:
    """Benchmark a local model."""
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    mem_before = measure_gpu_memory()

    start = time.time()
    results = evaluate_model(
        model_path=model_path,
        dataset_path="dataset/test.json",
        task_type="mixed",
        batch_size=batch_size,
        pipeline_re=pipeline_re,
        model_type=model_type,
    )
    elapsed = time.time() - start

    mem_peak = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0

    return {
        "model_path": model_path,
        "model_type": model_type,
        "ner_f1": results.get("ner_f1", 0),
        "re_f1": results.get("re_f1", 0),
        "avg_f1": results.get("avg_f1", 0),
        "inference_time_sec": elapsed,
        "samples_per_sec": len(test_data) / elapsed,
        "gpu_memory_peak_mb": mem_peak,
        "total_samples": len(test_data),
    }


def benchmark_llm(api_key: str = None, base_url: str = None, model: str = "deepseek-chat") -> Dict:
    """Benchmark LLM API extraction."""
    from src.baselines.llm_baseline import get_deepseek_client, evaluate_ner, evaluate_re

    test_data = load_json("dataset/test.json")
    client = get_deepseek_client(api_key, base_url)

    # NER
    logger.info("Benchmarking LLM NER (zero-shot)...")
    start = time.time()
    ner_results = evaluate_ner(client, test_data, "zero_shot", [], model, 0.0)
    ner_time = time.time() - start

    # RE (only RE samples)
    re_data = [s for s in test_data if s.get("relations")]
    logger.info("Benchmarking LLM RE (zero-shot)...")
    start = time.time()
    re_results = evaluate_re(client, re_data, "zero_shot", [], model, 0.0)
    re_time = time.time() - start

    total_time = ner_time + re_time

    # Estimate API cost (rough: ~$0.002 per 1K tokens for DeepSeek)
    # Assume ~500 tokens per request (input + output)
    total_requests = len(test_data) + len(re_data)
    estimated_tokens = total_requests * 500
    estimated_cost = estimated_tokens / 1000 * 0.002

    return {
        "model": model,
        "mode": "zero_shot",
        "ner_f1": ner_results.get("f1", 0),
        "re_f1": re_results.get("f1", 0),
        "avg_f1": (ner_results.get("f1", 0) + re_results.get("f1", 0)) / 2,
        "ner_time_sec": ner_time,
        "re_time_sec": re_time,
        "total_time_sec": total_time,
        "samples_per_sec": len(test_data) / total_time,
        "total_requests": total_requests,
        "estimated_tokens": estimated_tokens,
        "estimated_cost_usd": estimated_cost,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_paths", type=str, nargs="+", default=[])
    parser.add_argument("--model_types", type=str, nargs="+", default=[])
    parser.add_argument("--benchmark_llm", action="store_true")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--llm_model", type=str, default="deepseek-chat")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="output_baselines")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    test_data = load_json("dataset/test.json")
    all_results = []

    # Benchmark local models
    for i, model_path in enumerate(args.model_paths):
        model_type = args.model_types[i] if i < len(args.model_types) else "seq2seq"
        logger.info(f"Benchmarking {model_path} (type={model_type})...")
        try:
            result = benchmark_model(model_path, test_data, model_type, args.batch_size)
            all_results.append(result)
            logger.info(f"  NER F1: {result['ner_f1']:.4f}, RE F1: {result['re_f1']:.4f}, "
                        f"Speed: {result['samples_per_sec']:.2f} samples/sec, "
                        f"GPU: {result['gpu_memory_peak_mb']:.0f} MB")
        except Exception as e:
            logger.error(f"Failed to benchmark {model_path}: {e}")

    # Benchmark LLM
    if args.benchmark_llm:
        logger.info("Benchmarking LLM (zero-shot)...")
        try:
            llm_result = benchmark_llm(args.api_key, args.base_url, args.llm_model)
            all_results.append(llm_result)
            logger.info(f"  NER F1: {llm_result['ner_f1']:.4f}, RE F1: {llm_result['re_f1']:.4f}, "
                        f"Speed: {llm_result['samples_per_sec']:.2f} samples/sec, "
                        f"Est. Cost: ${llm_result['estimated_cost_usd']:.4f}")
        except Exception as e:
            logger.error(f"Failed to benchmark LLM: {e}")

    # Print comparison table
    print("\n" + "=" * 100)
    print(f"{'Model':<40} {'NER F1':>8} {'RE F1':>8} {'Avg F1':>8} {'Speed':>12} {'GPU MB':>10} {'Cost':>10}")
    print("=" * 100)
    for r in all_results:
        name = r.get("model_path", r.get("model", "unknown"))
        if len(name) > 38:
            name = "..." + name[-35:]
        speed = f"{r.get('samples_per_sec', 0):.2f} s/s"
        gpu = f"{r.get('gpu_memory_peak_mb', 0):.0f}" if r.get('gpu_memory_peak_mb') else "N/A"
        cost = f"${r.get('estimated_cost_usd', 0):.4f}" if r.get('estimated_cost_usd') else "N/A"
        print(f"{name:<40} {r.get('ner_f1', 0):>8.4f} {r.get('re_f1', 0):>8.4f} {r.get('avg_f1', 0):>8.4f} {speed:>12} {gpu:>10} {cost:>10}")
    print("=" * 100)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "efficiency_comparison.json"), "w") as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
