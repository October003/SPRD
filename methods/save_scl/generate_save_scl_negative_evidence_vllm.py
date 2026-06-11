#!/usr/bin/env python3
"""Generate Student negative evidence for SAVE-SCL using vLLM.

This script uses an early/weak Student checkpoint to generate evidence for
gold-positive relation pairs.  The generated evidence is NOT used as a normal
training target.  It will later be filtered and paired with Teacher-verified
positive evidence as a contrastive negative.

Recommended generator:
- Pair-RE Gold Only final checkpoint; or
- an early Pair-RE + Evidence checkpoint.

Input:
- Stage-2 Pair-RE train JSONL produced by build_stage2_pair_re_data.py.
  The script reads records with task_type == "re_pair_evidence_oracle".

Output:
- JSONL rows containing student-generated evidence candidates.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from transformers import AutoTokenizer

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from stage2_pair_re_protocol import load_records, save_jsonl


def build_negative_evidence_prompt(
    positive_prompt: str,
    gold_label: str,
    head_id: str = "",
    tail_id: str = "",
) -> str:
    """Ask the old Student for a grounded but unsupported/confusing rationale.

    The output format intentionally stays identical to the positive evidence
    task so downstream NLL computation is comparable.  The instruction changes
    the semantic target: produce evidence that should be *less* likely than the
    teacher-verified positive evidence for the same input.
    """
    replacements = {
        "[TASK] justify one positive relation pair with grounded evidence":
            "[TASK] generate one unsupported hard-negative relation evidence candidate",
        "[GOLD_RELATION_TO_JUSTIFY]":
            "[TARGET_RELATION_TO_AVOID_AS_SUPPORTED_EVIDENCE]",
        "[RELATION_REASON] <source-grounded reason>":
            "[RELATION_REASON] <why this evidence is tempting but does not support the target relation>",
    }
    prompt = positive_prompt
    for old, new in replacements.items():
        prompt = prompt.replace(old, new)
    instruction = f"""[NEGATIVE_EVIDENCE_INSTRUCTIONS]
Generate a hard negative evidence block for the target relation {gold_label}.
Use the same HEAD_ID, TAIL_ID, and RELATION fields as the target relation.
Choose a contiguous passage and trigger from TEXT that are related to the entities but do NOT actually support the target relation.
Do not copy the teacher positive evidence.
Do not explain that the target relation is correct.
Return exactly one evidence block in OUTPUT_FORMAT.
The response must start exactly with these three lines:
[HEAD_ID] {head_id}
[RELATION] {gold_label}
[TAIL_ID] {tail_id}

Then complete exactly these four lines:
[EVIDENCE_PASSAGE] <contiguous source passage from TEXT>
[REFERENCE_BRIDGE] <source phrase or NONE>
[TRIGGER] <source phrase from TEXT>
[RELATION_REASON] <one sentence explaining why this related evidence does not support {gold_label}>

"""
    marker = "[OUTPUT_FORMAT]"
    if marker in prompt:
        return prompt.replace(marker, instruction + marker, 1)
    return instruction + prompt

LOGGER = logging.getLogger("generate_save_scl_negative_evidence_vllm")


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected bool, got {value!r}")


def configure_logging(output_path: str, level: str = "INFO") -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(Path(output_path).with_suffix(".log")), encoding="utf-8"),
        ],
        force=True,
    )


def apply_chat_template(
    tokenizer,
    prompt: str,
    use_chat_template: bool,
    disable_thinking: bool,
) -> str:
    if not use_chat_template:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        if disable_thinking:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return prompt


def load_positive_evidence_records(
    path: str,
    max_records: Optional[int],
    prompt_mode: str,
    shard_index: int = 0,
    num_shards: int = 1,
) -> List[Dict[str, Any]]:
    records = []
    if num_shards <= 0:
        raise ValueError("--num_shards must be positive")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard_index must be in [0, num_shards)")
    positive_index = 0
    for row in load_records(path):
        if row.get("task_type") != "re_pair_evidence_oracle":
            continue
        if row.get("evidence_status") != "accepted":
            continue
        if not row.get("model_input") or not row.get("target_text"):
            continue
        if positive_index % num_shards != shard_index:
            positive_index += 1
            continue
        row = dict(row)
        if prompt_mode == "negative":
            row["generation_prompt"] = build_negative_evidence_prompt(
                str(row["model_input"]),
                str(row.get("pair_label") or row.get("relation_to_justify", {}).get("label") or ""),
                str((row.get("head_candidate") or {}).get("id", "")),
                str((row.get("tail_candidate") or {}).get("id", "")),
            )
        else:
            row["generation_prompt"] = row["model_input"]
        records.append(row)
        positive_index += 1
        if max_records and max_records > 0 and len(records) >= max_records:
            break
    if not records:
        raise ValueError(
            "No re_pair_evidence_oracle records found. "
            "Run build_stage2_pair_re_data.py with --include_evidence true first."
        )
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate self-adversarial student negative evidence with vLLM."
    )
    parser.add_argument("--generator_model_path", required=True, help="LoRA adapter path or merged model path")
    parser.add_argument("--base_model_name", default=None, help="Required when generator_model_path is a LoRA adapter")
    parser.add_argument("--train_path", default=None, help="Accepted for command compatibility; unused.")
    parser.add_argument("--stage2_pair_train_path", required=True)
    parser.add_argument("--schema_path", default=None, help="Accepted for command compatibility; unused.")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--prompt_mode", default="negative", choices=["negative", "positive"])

    parser.add_argument("--dtype", default="half", choices=["auto", "half", "float16", "bfloat16", "float", "float32"])
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--enable_lora", type=str2bool, nargs="?", const=True, default=True)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)

    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--disable_thinking", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(args.output_path, args.log_level)

    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError as exc:
        raise ImportError("Install vLLM first: pip install vllm") from exc

    records = load_positive_evidence_records(
        args.stage2_pair_train_path,
        args.max_records,
        args.prompt_mode,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    LOGGER.info(
        "Loaded %d positive relation-evidence prompts for shard %d/%d",
        len(records),
        args.shard_index,
        args.num_shards,
    )

    adapter_mode = bool(args.base_model_name) and args.enable_lora
    model_name = args.base_model_name if adapter_mode else args.generator_model_path
    tokenizer_name = args.base_model_name or args.generator_model_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=False,
        trust_remote_code=args.trust_remote_code,
    )

    prompts = [
        apply_chat_template(
            tokenizer,
            row["generation_prompt"],
            use_chat_template=args.use_chat_template,
            disable_thinking=args.disable_thinking,
        )
        for row in records
    ]

    llm = LLM(
        model=model_name,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=args.trust_remote_code,
        enable_lora=adapter_mode and args.enable_lora,
        enforce_eager=True,
        disable_custom_all_reduce=True,
    )

    sampling = SamplingParams(
        n=args.num_return_sequences,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    lora_request = None
    if adapter_mode:
        lora_request = LoRARequest("student_negative_evidence_generator", 1, args.generator_model_path)

    outputs: List[Dict[str, Any]] = []
    for start in range(0, len(prompts), args.batch_size):
        prompt_batch = prompts[start:start + args.batch_size]
        record_batch = records[start:start + args.batch_size]
        LOGGER.info("Generating batch %d-%d / %d", start, start + len(prompt_batch), len(prompts))
        generated = llm.generate(prompt_batch, sampling, lora_request=lora_request)
        for source_row, request_output in zip(record_batch, generated):
            for generation_index, completion in enumerate(request_output.outputs):
                outputs.append({
                    "format_version": "save_scl_negative_evidence_raw_v1",
                    "source_stage2_record_id": source_row.get("id"),
                    "source_id": source_row.get("source_id"),
                    "raw_index": source_row.get("raw_index"),
                    "task_type": "student_negative_re_pair_evidence",
                    "pair_label": source_row.get("pair_label"),
                    "head_candidate": source_row.get("head_candidate"),
                    "tail_candidate": source_row.get("tail_candidate"),
                    "relation_to_justify": source_row.get("relation_to_justify"),
                    "model_input": source_row.get("model_input"),
                    "generation_prompt": source_row.get("generation_prompt"),
                    "teacher_positive_target": source_row.get("target_text"),
                    "student_negative_output": completion.text,
                    "generation_index": generation_index,
                    "finish_reason": completion.finish_reason,
                    "generator_model_path": args.generator_model_path,
                    "base_model_name": args.base_model_name,
                    "generation_params": {
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "max_new_tokens": args.max_new_tokens,
                        "num_return_sequences": args.num_return_sequences,
                        "seed": args.seed,
                    },
                })

    save_jsonl(outputs, args.output_path)
    report = {
        "input_positive_records": len(records),
        "generated_rows": len(outputs),
        "generator_model_path": args.generator_model_path,
        "base_model_name": args.base_model_name,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_return_sequences": args.num_return_sequences,
        "max_new_tokens": args.max_new_tokens,
        "prompt_mode": args.prompt_mode,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "output_path": args.output_path,
    }
    Path(str(args.output_path) + ".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    LOGGER.info("Saved %d generated rows to %s", len(outputs), args.output_path)


if __name__ == "__main__":
    main()
