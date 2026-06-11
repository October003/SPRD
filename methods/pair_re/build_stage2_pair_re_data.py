#!/usr/bin/env python3
"""Build Stage-2 Full-Pair RE training data for one shared generative Student.

Protocol
--------
The same Student model learns four tasks:
- ``ner_predict``: text -> entity text/label/occurrence.
- ``re_pair_predict_oracle``: text + one ordered GOLD entity pair
  -> one relation label or ``NO_RELATION``.
- ``ner_evidence``: auxiliary verified entity-evidence generation.
- ``re_pair_evidence_oracle``: auxiliary verified evidence for one positive
  gold relation pair.

Important boundary
------------------
This builder samples negative relation pairs ONLY for TRAINING efficiency and
class balance. Validation/test evaluation must enumerate ALL directed
non-self entity pairs; that behaviour is implemented in the Pair-RE loader and
evaluator. No teacher API is called here: existing accepted evidence is reused
offline. Both legacy Stage-1 V6 evidence and V3 teacher/MIMO auxiliary evidence
are supported.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from stage2_pair_re_protocol import (
    FORMAT_VERSION,
    NO_RELATION,
    SOURCE_EVIDENCE_VERSION,
    build_candidates,
    build_ner_evidence_prompt,
    build_ner_prompt,
    build_re_pair_evidence_prompt,
    build_re_pair_prompt,
    enumerate_directed_pairs,
    gold_labels_by_pair,
    load_records,
    load_schema,
    model_candidate,
    ner_target,
    occurrence_for_span,
    re_pair_target,
    relation_to_ids,
    save_jsonl,
    single_pair_label,
    source_id_for_sample,
    validate_raw_sample,
)

TAG_PATTERN = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {value!r}")


def split_blocks(text: str, first_tag: str) -> List[str]:
    if not text or f"[{first_tag}]" not in text:
        return []
    marker = re.compile(rf"(?=^\[{re.escape(first_tag)}\]\s*)", re.MULTILINE)
    return [block.strip() for block in marker.split(str(text)) if block.strip()]


def parse_tags(block: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for line in str(block).splitlines():
        match = TAG_PATTERN.match(line.strip())
        if match:
            parsed[match.group(1)] = match.group(2).strip()
    return parsed


def base_record(
    sample: Dict[str, Any],
    raw_index: int,
    task_type: str,
    family: str,
    supervision: str,
    model_input: str,
    target_text: str,
) -> Dict[str, Any]:
    source_id = source_id_for_sample(sample, raw_index)
    return {
        "source_id": source_id,
        "raw_index": raw_index,
        "source_text": sample["text"],
        "task_type": task_type,
        "task_family": family,
        "supervision_type": supervision,
        "model_input": model_input,
        "target_text": target_text,
        "loss_weight": 1.0,
        "evidence_status": "accepted" if supervision == "evidence" else None,
        "format_version": FORMAT_VERSION,
    }


def ner_prediction_record(
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="ner_predict",
        family="ner",
        supervision="predict",
        model_input=build_ner_prompt(sample["text"], schema),
        target_text=json.dumps(ner_target(sample), ensure_ascii=False, separators=(",", ":")),
    )
    record.update({
        "id": f"{record['source_id']}_ner_predict",
        "gold_entities": sample.get("entities", []),
        "gold_relations": [],
    })
    return record


def pair_prediction_record(
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
    head: Dict[str, Any],
    tail: Dict[str, Any],
    label: str,
    negative_sampling_reason: Optional[str] = None,
) -> Dict[str, Any]:
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="re_pair_predict_oracle",
        family="re",
        supervision="predict",
        model_input=build_re_pair_prompt(sample["text"], head, tail, schema),
        target_text=json.dumps(re_pair_target(label), ensure_ascii=False, separators=(",", ":")),
    )
    record.update({
        "id": f"{record['source_id']}_re_pair_{head['id']}_{tail['id']}_{label}",
        "pair_label": label,
        "is_positive_pair": label != NO_RELATION,
        "negative_sampling_reason": negative_sampling_reason,
        "head_candidate": model_candidate(head),
        "tail_candidate": model_candidate(tail),
        "head_candidate_full": dict(head),
        "tail_candidate_full": dict(tail),
        "gold_entities": sample.get("entities", []),
        "gold_relations": sample.get("relations", []) if label != NO_RELATION else [],
    })
    return record


def convert_ner_evidence_target(old_target: str, sample: Dict[str, Any]) -> Optional[str]:
    """Convert Stage-1 absolute offsets into the occurrence-based NER target."""
    entity_lookup = {
        (str(entity["text"]), int(entity["start"]), int(entity["end"]), str(entity["label"]))
        for entity in sample.get("entities", [])
    }
    converted: List[str] = []
    for block in split_blocks(old_target, "ENTITY"):
        values = parse_tags(block)
        try:
            key = (values["ENTITY"], int(values["START"]), int(values["END"]), values["TYPE"])
        except (KeyError, TypeError, ValueError):
            return None
        if key not in entity_lookup:
            return None
        occurrence = occurrence_for_span(sample["text"], key[0], key[1], key[2])
        converted.append("\n".join([
            f"[ENTITY] {key[0]}",
            f"[TYPE] {key[3]}",
            f"[OCCURRENCE] {occurrence}",
            f"[EVIDENCE_SPAN] {values.get('EVIDENCE_SPAN', key[0])}",
            f"[CONTEXT_TRIGGER] {values.get('CONTEXT_TRIGGER', '')}",
            f"[BOUNDARY_REASON] {values.get('BOUNDARY_REASON', '')}",
        ]))
    return "\n\n".join(converted) if converted else None


def ner_evidence_record(
    stage1_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if stage1_record.get("evidence_status") != "accepted":
        return None
    target = convert_ner_evidence_target(
        str(stage1_record.get("evidence_target") or stage1_record.get("target_text") or ""),
        sample,
    )
    if not target:
        return None
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="ner_evidence",
        family="ner",
        supervision="evidence",
        model_input=build_ner_evidence_prompt(sample["text"], schema),
        target_text=target,
    )
    record.update({
        "id": f"{record['source_id']}_ner_evidence",
        "source_evidence_score": stage1_record.get("evidence_score"),
        "source_evidence_version": stage1_record.get("format_version"),
        "gold_entities": sample.get("entities", []),
        "gold_relations": [],
    })
    return record


def selected_relation_evidence_block(audit: Dict[str, Any]) -> Optional[str]:
    if audit.get("evidence_status") != "accepted":
        return None
    candidates = audit.get("candidates") or []
    selected_index = audit.get("selected_candidate_index")
    if isinstance(selected_index, int) and 0 <= selected_index < len(candidates):
        chosen = candidates[selected_index]
        if chosen.get("accepted") and isinstance(chosen.get("text"), str):
            return chosen["text"]
    accepted = [
        candidate.get("text") for candidate in candidates
        if candidate.get("accepted") and isinstance(candidate.get("text"), str)
    ]
    return accepted[0] if len(accepted) == 1 else None


def converted_re_pair_evidence_target(
    evidence_block: str,
    relation_id: Dict[str, str],
) -> Optional[str]:
    values = parse_tags(evidence_block)
    required = ("EVIDENCE_PASSAGE", "REFERENCE_BRIDGE", "TRIGGER", "RELATION_REASON")
    if any(name not in values for name in required):
        return None
    return "\n".join([
        f"[HEAD_ID] {relation_id['head_id']}",
        f"[RELATION] {relation_id['label']}",
        f"[TAIL_ID] {relation_id['tail_id']}",
        f"[EVIDENCE_PASSAGE] {values['EVIDENCE_PASSAGE']}",
        f"[REFERENCE_BRIDGE] {values['REFERENCE_BRIDGE']}",
        f"[TRIGGER] {values['TRIGGER']}",
        f"[RELATION_REASON] {values['RELATION_REASON']}",
    ])


def re_pair_evidence_records(
    stage1_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Recover accepted relation-wise evidence, including partial V6 aggregates."""
    candidates = build_candidates(sample)
    by_id = {str(candidate["id"]): candidate for candidate in candidates}
    recovered: List[Tuple[int, Dict[str, Any], str, float, bool]] = []
    audits = stage1_record.get("relation_evidence_audit") or []

    if audits:
        for audit in audits:
            evidence_block = selected_relation_evidence_block(audit)
            relation = audit.get("relation")
            if evidence_block and isinstance(relation, dict):
                recovered.append((
                    int(audit.get("relation_index", len(recovered))),
                    relation,
                    evidence_block,
                    float(audit.get("evidence_score") or 0.0),
                    stage1_record.get("evidence_status") != "accepted",
                ))
    elif stage1_record.get("evidence_status") == "accepted":
        blocks = split_blocks(
            str(stage1_record.get("evidence_target") or stage1_record.get("target_text") or ""),
            "HEAD",
        )
        for relation_index, (relation, evidence_block) in enumerate(
            zip(sample.get("relations", []), blocks)
        ):
            recovered.append((
                relation_index,
                relation,
                evidence_block,
                float(stage1_record.get("evidence_score") or 0.0),
                False,
            ))

    records: List[Dict[str, Any]] = []
    recovered_from_partial = 0
    seen: Set[Tuple[str, str, str]] = set()
    for relation_index, relation, evidence_block, score, is_partial_recovery in recovered:
        try:
            relation_id = relation_to_ids(relation, candidates)
        except ValueError:
            continue
        key = (relation_id["head_id"], relation_id["label"], relation_id["tail_id"])
        if key in seen:
            continue
        target = converted_re_pair_evidence_target(evidence_block, relation_id)
        if not target:
            continue
        head = by_id[relation_id["head_id"]]
        tail = by_id[relation_id["tail_id"]]
        record = base_record(
            sample=sample,
            raw_index=raw_index,
            task_type="re_pair_evidence_oracle",
            family="re",
            supervision="evidence",
            model_input=build_re_pair_evidence_prompt(
                sample["text"], head, tail, relation_id["label"], schema
            ),
            target_text=target,
        )
        record.update({
            "id": f"{record['source_id']}_re_pair_evidence_{relation_index:03d}",
            "pair_label": relation_id["label"],
            "is_positive_pair": True,
            "head_candidate": model_candidate(head),
            "tail_candidate": model_candidate(tail),
            "head_candidate_full": dict(head),
            "tail_candidate_full": dict(tail),
            "relation_to_justify": relation_id,
            "source_evidence_score": score,
            "source_evidence_version": stage1_record.get("format_version"),
            "gold_entities": sample.get("entities", []),
            "gold_relations": [relation],
        })
        records.append(record)
        seen.add(key)
        recovered_from_partial += int(is_partial_recovery)
    return records, recovered_from_partial


def v3_relation_evidence_target(output_text: str, relation_id: Dict[str, str]) -> Optional[str]:
    values = parse_tags(output_text)
    required = ("EVIDENCE_PASSAGE", "TRIGGER", "RELATION_REASON")
    if any(name not in values for name in required):
        return None
    bridge = values.get("REFERENCE_BRIDGE") or values.get("ARGUMENT_LINK") or "NONE"
    return "\n".join([
        f"[HEAD_ID] {relation_id['head_id']}",
        f"[RELATION] {relation_id['label']}",
        f"[TAIL_ID] {relation_id['tail_id']}",
        f"[EVIDENCE_PASSAGE] {values['EVIDENCE_PASSAGE']}",
        f"[REFERENCE_BRIDGE] {bridge}",
        f"[TRIGGER] {values['TRIGGER']}",
        f"[RELATION_REASON] {values['RELATION_REASON']}",
    ])


def v3_ner_evidence_record(
    teacher_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if teacher_record.get("evidence_status") != "accepted":
        return None
    target = convert_ner_evidence_target(str(teacher_record.get("output_text") or ""), sample)
    if not target:
        return None
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="ner_evidence",
        family="ner",
        supervision="evidence",
        model_input=build_ner_evidence_prompt(sample["text"], schema),
        target_text=target,
    )
    record.update({
        "id": f"{record['source_id']}_ner_evidence_v3",
        "source_evidence_score": None,
        "source_evidence_version": teacher_record.get("format_version"),
        "teacher_model": teacher_record.get("teacher_model"),
        "gold_entities": sample.get("entities", []),
        "gold_relations": [],
    })
    return record


def v3_re_pair_evidence_record(
    teacher_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if teacher_record.get("evidence_status") != "accepted":
        return None
    relations = teacher_record.get("gold_relations") or []
    if len(relations) != 1 or not isinstance(relations[0], dict):
        return None
    candidates = build_candidates(sample)
    by_id = {str(candidate["id"]): candidate for candidate in candidates}
    try:
        relation_id = relation_to_ids(relations[0], candidates)
    except ValueError:
        return None
    target = v3_relation_evidence_target(str(teacher_record.get("output_text") or ""), relation_id)
    if not target:
        target = converted_re_pair_evidence_target(str(teacher_record.get("output_text") or ""), relation_id)
    if not target:
        return None
    head = by_id[relation_id["head_id"]]
    tail = by_id[relation_id["tail_id"]]
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="re_pair_evidence_oracle",
        family="re",
        supervision="evidence",
        model_input=build_re_pair_evidence_prompt(sample["text"], head, tail, relation_id["label"], schema),
        target_text=target,
    )
    record.update({
        "id": f"{record['source_id']}_re_pair_evidence_v3_{int(teacher_record.get('relation_index') or 0):03d}",
        "pair_label": relation_id["label"],
        "is_positive_pair": True,
        "head_candidate": model_candidate(head),
        "tail_candidate": model_candidate(tail),
        "head_candidate_full": dict(head),
        "tail_candidate_full": dict(tail),
        "relation_to_justify": relation_id,
        "source_evidence_score": None,
        "source_evidence_version": teacher_record.get("format_version"),
        "teacher_model": teacher_record.get("teacher_model"),
        "gold_entities": sample.get("entities", []),
        "gold_relations": [relations[0]],
    })
    return record


def positive_pair_labels(
    sample: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    source_id: str,
) -> Dict[Tuple[str, str], str]:
    labels_by_pair = gold_labels_by_pair(sample, candidates)
    labels: Dict[Tuple[str, str], str] = {}
    for pair_key, label_set in labels_by_pair.items():
        labels[pair_key] = single_pair_label(
            label_set, source_id, pair_key[0], pair_key[1]
        )
    return labels


def rank_negative_pair(
    head: Dict[str, Any],
    tail: Dict[str, Any],
    positive_pairs: Dict[Tuple[str, str], str],
    positive_signatures: Set[Tuple[str, str]],
    positive_heads: Set[str],
    positive_tails: Set[str],
) -> Tuple[int, str]:
    """Prioritise informative negatives without filtering evaluation candidates."""
    key = (str(head["id"]), str(tail["id"]))
    reversed_key = (key[1], key[0])
    signature = (str(head["label"]), str(tail["label"]))
    if reversed_key in positive_pairs:
        return 4, "reversed_positive_direction"
    if signature in positive_signatures:
        return 3, "same_type_signature_as_positive"
    if key[0] in positive_heads or key[1] in positive_tails:
        return 2, "shares_positive_endpoint"
    return 1, "random_non_gold_pair"


def sample_negative_pairs(
    candidates: Sequence[Dict[str, Any]],
    positive_pairs: Dict[Tuple[str, str], str],
    negative_count: int,
    rng: random.Random,
    allow_reverse_negatives: bool = False,
    strategy: str = "hard",
    exclude_same_type_signature: bool = False,
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any], str]], int]:
    if negative_count <= 0:
        return [], 0
    positive_signatures: Set[Tuple[str, str]] = set()
    positive_heads: Set[str] = set()
    positive_tails: Set[str] = set()
    by_id = {str(candidate["id"]): candidate for candidate in candidates}
    for head_id, tail_id in positive_pairs:
        positive_signatures.add((str(by_id[head_id]["label"]), str(by_id[tail_id]["label"])))
        positive_heads.add(head_id)
        positive_tails.add(tail_id)

    pools: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any], str]]] = defaultdict(list)
    skipped_reverse_pairs = 0
    for head, tail in enumerate_directed_pairs(candidates):
        pair_key = (str(head["id"]), str(tail["id"]))
        if pair_key in positive_pairs:
            continue
        # The inverse of a labelled pair can be semantically ambiguous for relations
        # such as CON (belonging/alias/category). Do not automatically turn it into
        # a negative unless an audited experiment explicitly requests that behaviour.
        if (pair_key[1], pair_key[0]) in positive_pairs and not allow_reverse_negatives:
            skipped_reverse_pairs += 1
            continue
        score, reason = rank_negative_pair(
            head, tail, positive_pairs, positive_signatures, positive_heads, positive_tails
        )
        if exclude_same_type_signature and reason == "same_type_signature_as_positive":
            continue
        if strategy == "conservative":
            score = {
                "random_non_gold_pair": 4,
                "shares_positive_endpoint": 3,
                "same_type_signature_as_positive": 1,
                "reversed_positive_direction": 0,
            }.get(reason, score)
        pools[score].append((head, tail, reason))

    selected: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
    for score in sorted(pools, reverse=True):
        bucket = pools[score]
        rng.shuffle(bucket)
        take = min(len(bucket), negative_count - len(selected))
        selected.extend(bucket[:take])
        if len(selected) >= negative_count:
            break
    return selected, skipped_reverse_pairs


def build_dataset(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_samples = load_records(args.raw_train_path)
    schema = load_schema(args.schema_path)
    stage1_records = load_records(args.stage1_v6_path) if args.stage1_v6_path else []
    aux_evidence_records = load_records(args.aux_evidence_path) if args.aux_evidence_path else []

    errors: List[str] = []
    for raw_index, sample in enumerate(raw_samples):
        errors.extend(validate_raw_sample(sample, raw_index))
    if errors:
        raise ValueError("Invalid raw training data:\n" + "\n".join(errors[:50]))

    stage1_by_index: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for record in stage1_records:
        try:
            stage1_by_index[int(record["raw_index"])].append(record)
        except (KeyError, TypeError, ValueError):
            continue
    aux_by_index: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for record in aux_evidence_records:
        try:
            aux_by_index[int(record["raw_index"])].append(record)
        except (KeyError, TypeError, ValueError):
            continue

    output: List[Dict[str, Any]] = []
    stats = Counter()
    evidence_skipped = Counter()
    relation_label_counts = Counter()
    negative_reason_counts = Counter()
    multi_label_conflicts: List[str] = []
    recovered_from_partial = 0
    positive_pair_coverage = 0
    skipped_reverse_negative_candidates = 0

    for raw_index, sample in enumerate(raw_samples):
        source_id = source_id_for_sample(sample, raw_index)
        candidates = build_candidates(sample)
        output.append(ner_prediction_record(sample, raw_index, schema))
        stats["ner_predict"] += 1

        try:
            positive_pairs = positive_pair_labels(sample, candidates, source_id)
        except ValueError as exc:
            multi_label_conflicts.append(str(exc))
            continue

        by_id = {str(candidate["id"]): candidate for candidate in candidates}
        for (head_id, tail_id), label in sorted(positive_pairs.items()):
            output.append(pair_prediction_record(
                sample, raw_index, schema, by_id[head_id], by_id[tail_id], label
            ))
            stats["re_pair_predict_oracle_positive"] += 1
            relation_label_counts[label] += 1
            positive_pair_coverage += 1

        if positive_pairs:
            negative_count = int(math.ceil(len(positive_pairs) * args.negative_ratio))
        else:
            negative_count = int(args.empty_sample_negative_pairs)
        rng = random.Random(args.seed + raw_index * 1009)
        negative_pairs, skipped_reverse = sample_negative_pairs(
            candidates=candidates,
            positive_pairs=positive_pairs,
            negative_count=negative_count,
            rng=rng,
            allow_reverse_negatives=args.allow_reverse_negatives,
            strategy=args.negative_strategy,
            exclude_same_type_signature=args.exclude_same_type_signature_negatives,
        )
        skipped_reverse_negative_candidates += skipped_reverse
        for head, tail, reason in negative_pairs:
            output.append(pair_prediction_record(
                sample, raw_index, schema, head, tail, NO_RELATION,
                negative_sampling_reason=reason,
            ))
            stats["re_pair_predict_oracle_negative"] += 1
            negative_reason_counts[reason] += 1

        if not args.include_evidence or args.evidence_mode == "none":
            continue
        seen_evidence_ids: Set[str] = set()
        for stage1_record in stage1_by_index.get(raw_index, []):
            source_text = stage1_record.get("text") or stage1_record.get("source_text")
            if source_text and source_text != sample.get("text"):
                evidence_skipped["stage1_source_text_mismatch"] += 1
                continue
            if stage1_record.get("task_type") == "ner_evidence":
                if args.evidence_mode not in {"all", "entity_only"}:
                    continue
                converted = ner_evidence_record(stage1_record, sample, raw_index, schema)
                if converted:
                    if converted["id"] in seen_evidence_ids:
                        evidence_skipped["duplicate_converted_id"] += 1
                        continue
                    seen_evidence_ids.add(converted["id"])
                    output.append(converted)
                    stats["ner_evidence"] += 1
                else:
                    evidence_skipped["stage1_ner_evidence_not_converted"] += 1
            elif stage1_record.get("task_type") in {"re_evidence", "re_evidence_oracle"}:
                if args.evidence_mode not in {"all", "relation_only"}:
                    continue
                converted, partial_count = re_pair_evidence_records(
                    stage1_record, sample, raw_index, schema
                )
                for record in converted:
                    if record["id"] in seen_evidence_ids:
                        evidence_skipped["duplicate_converted_id"] += 1
                        continue
                    seen_evidence_ids.add(record["id"])
                    output.append(record)
                    stats["re_pair_evidence_oracle"] += 1
                recovered_from_partial += partial_count

        for teacher_record in aux_by_index.get(raw_index, []):
            source_text = teacher_record.get("text") or teacher_record.get("source_text")
            if source_text and source_text != sample.get("text"):
                evidence_skipped["v3_source_text_mismatch"] += 1
                continue
            task_type = teacher_record.get("task_type")
            converted: Optional[Dict[str, Any]] = None
            if task_type == "entity_evidence_v2" and args.evidence_mode in {"all", "entity_only"}:
                converted = v3_ner_evidence_record(teacher_record, sample, raw_index, schema)
                if converted:
                    stats["ner_evidence"] += 1
            elif task_type == "relation_evidence_v2" and args.evidence_mode in {"all", "relation_only"}:
                converted = v3_re_pair_evidence_record(teacher_record, sample, raw_index, schema)
                if converted:
                    stats["re_pair_evidence_oracle"] += 1
            if converted:
                if converted["id"] in seen_evidence_ids:
                    evidence_skipped["duplicate_converted_id"] += 1
                    continue
                seen_evidence_ids.add(converted["id"])
                output.append(converted)
            elif task_type in {"entity_evidence_v2", "relation_evidence_v2"}:
                evidence_skipped[f"{task_type}_not_converted"] += 1

    if multi_label_conflicts:
        raise ValueError(
            "Pair-RE V1 is single-label, but multi-label gold pairs were found:\n"
            + "\n".join(multi_label_conflicts[:30])
        )

    positive_count = int(stats["re_pair_predict_oracle_positive"])
    negative_count = int(stats["re_pair_predict_oracle_negative"])
    gold_relation_count = sum(len(sample.get("relations", [])) for sample in raw_samples)
    report = {
        "format_version": FORMAT_VERSION,
        "source_evidence_version": "mixed" if stage1_records and aux_evidence_records else (
            "mimo_v3" if aux_evidence_records else SOURCE_EVIDENCE_VERSION
        ),
        "raw_train_samples": len(raw_samples),
        "input_stage1_records": len(stage1_records),
        "input_aux_evidence_records": len(aux_evidence_records),
        "include_evidence": bool(args.include_evidence),
        "evidence_mode": str(args.evidence_mode),
        "negative_ratio_requested": float(args.negative_ratio),
        "negative_strategy": str(args.negative_strategy),
        "exclude_same_type_signature_negatives": bool(args.exclude_same_type_signature_negatives),
        "empty_sample_negative_pairs_requested": int(args.empty_sample_negative_pairs),
        "seed": int(args.seed),
        "output_records": len(output),
        "task_counts": dict(sorted(stats.items())),
        "relation_positive_label_counts": dict(sorted(relation_label_counts.items())),
        "negative_sampling_reason_counts": dict(sorted(negative_reason_counts.items())),
        "evidence_skipped": dict(sorted(evidence_skipped.items())),
        "gold_relation_count": gold_relation_count,
        "positive_pair_records": positive_count,
        "positive_pair_gold_coverage": round(positive_pair_coverage / max(gold_relation_count, 1), 6),
        "negative_pair_records": negative_count,
        "allow_reverse_negatives": bool(args.allow_reverse_negatives),
        "skipped_reverse_negative_candidates": skipped_reverse_negative_candidates,
        "pair_positive_rate_in_training_records": round(
            positive_count / max(positive_count + negative_count, 1), 6
        ),
        "multi_label_pair_conflicts": 0,
        "relation_evidence_recovered_from_partially_rejected_v6_records": recovered_from_partial,
        "notes": [
            "NER remains occurrence-based and never asks the Student to generate character offsets.",
            "RE prediction is one ordered pair -> one label or NO_RELATION.",
            "Training negatives are sampled non-gold pairs only; full validation/test evaluation must enumerate all directed pairs.",
            "By default, reversed versions of gold pairs are not sampled as negatives because their semantics can be ambiguous for relations such as CON.",
            "Negative evidence for contrastive training is not generated in this first Pair-RE experiment.",
            "Conservative negative sampling ranks random non-gold pairs ahead of hard same-signature negatives.",
            "entity_only evidence mode keeps NER evidence and drops relation evidence.",
        ],
    }
    return output, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Stage-2 Pair-RE training records for the shared generative Student."
    )
    parser.add_argument("--raw_train_path", required=True, help="Raw gold train JSON/JSONL")
    parser.add_argument(
        "--stage1_v6_path",
        default=None,
        help="Existing Stage-1 Strict V6 augmented JSON/JSONL; omit for gold-only data.",
    )
    parser.add_argument(
        "--aux_evidence_path",
        default=None,
        help="Accepted V3 teacher/MIMO auxiliary evidence JSONL; can be used instead of or together with --stage1_v6_path.",
    )
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", default=None)
    parser.add_argument("--include_evidence", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument(
        "--evidence_mode",
        choices=("all", "entity_only", "relation_only", "none"),
        default="all",
        help="Which auxiliary evidence tasks to include when --include_evidence is true.",
    )
    parser.add_argument(
        "--negative_ratio",
        type=float,
        default=1.0,
        help="Sampled NO_RELATION pair count per positive pair in relation-positive texts.",
    )
    parser.add_argument(
        "--empty_sample_negative_pairs",
        type=int,
        default=1,
        help="NO_RELATION pairs sampled from each relation-empty text.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow_reverse_negatives",
        type=str2bool, nargs="?", const=True, default=False,
        help="Use reversed gold-relation pairs as NO_RELATION negatives only after manual audit.",
    )
    parser.add_argument(
        "--negative_strategy",
        choices=("hard", "conservative"),
        default="hard",
        help="hard prioritises same-signature negatives; conservative prefers lower-risk random negatives.",
    )
    parser.add_argument(
        "--exclude_same_type_signature_negatives",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Skip NO_RELATION candidates whose head/tail entity-type signature appears in a gold relation in the same text.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.negative_ratio < 0:
        raise ValueError("--negative_ratio must be non-negative")
    if args.empty_sample_negative_pairs < 0:
        raise ValueError("--empty_sample_negative_pairs must be non-negative")
    rows, report = build_dataset(args)
    save_jsonl(rows, args.output_path)
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
