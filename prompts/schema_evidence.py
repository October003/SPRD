"""Module A/B/C/D prompts for SPRD.

This module defines schema-aware prompt templates used by src/augment_sprd.py:
- Module A: evidence distillation for gold NER/RE labels
- Module B: discriminative verification for candidate labels
- Module D: candidate discovery and hard-negative explanations

The key design requirement is parser alignment: generated outputs must use stable
block delimiters ([ENTITY] for NER, [HEAD] for RE) and stable field tags so that
parse_evidence_entities(), parse_evidence_relations(), and verification block
matching can recover one block per item.
"""

from __future__ import annotations

from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Schema formatting helpers
# ---------------------------------------------------------------------------

_ENTITY_DESCRIPTIONS = {
    "CROP": "crop species, crop names, or crop categories (e.g., 谷子, maize)",
    "VAR": "crop varieties/cultivars/lines (e.g., 晋谷21号, Chang 7-2)",
    "TRT": "phenotypic, agronomic, quality, yield, morphology, resistance, or physiological traits (e.g., 株高, 千粒重, 抗倒伏性)",
    "GST": "growth stage or phenological period (e.g., 出苗期, 拔节期, flowering stage)",
    "GENE": "genes or gene symbols (e.g., Waxy, Rht-B1)",
    "QTL": "quantitative trait loci (e.g., qPH3.1)",
    "MRK": "molecular markers (e.g., SSR-Xgwm20, SNP marker)",
    "CHR": "chromosomes or chromosome regions (e.g., Chr1, chromosome 2H)",
    "BM": "breeding, selection, and genetic/statistical analysis methods (e.g., 杂交育种, 回交, marker-assisted selection, GWAS, genome-wide association study, LD/linkage disequilibrium, genetic structure, population structure, clustering, phylogeny, PCA, kinship analysis, haplotype analysis, QTL mapping, association mapping)",
    "CROSS": "parent lines or cross combinations (e.g., A×B, female parent × male parent)",
    "ABS": "abiotic stress (e.g., 干旱胁迫, 盐胁迫, low temperature)",
    "BIS": "biotic stress (e.g., 螟虫, 蚜虫, disease/pathogen stress)",
}


def _as_sorted_list(value: Any) -> list[str]:
    """Convert schema values into a deterministic list of strings."""
    if value is None:
        return []
    if isinstance(value, dict):
        return sorted(str(k) for k in value.keys() if k is not None)
    if isinstance(value, (set, list, tuple)):
        return sorted(str(v) for v in value if v is not None)
    return [str(value)]


def _normalize_pattern(pattern: Any) -> tuple[list[str], list[str]]:
    """Normalize relation constraint patterns into (heads, tails).

    Supports the formats commonly used across schema.yaml variants:
    - {"head": ["VAR"], "tail": ["BM"]}
    - {"head_type": "VAR", "tail_type": "BM"}
    - {"heads": [...], "tails": [...]}
    - ["VAR", "BM"] or ("VAR", "BM")
    """
    if isinstance(pattern, dict):
        heads = (
            pattern.get("head")
            or pattern.get("heads")
            or pattern.get("head_type")
            or pattern.get("head_types")
            or pattern.get("subject")
            or pattern.get("subject_types")
        )
        tails = (
            pattern.get("tail")
            or pattern.get("tails")
            or pattern.get("tail_type")
            or pattern.get("tail_types")
            or pattern.get("object")
            or pattern.get("object_types")
        )
        return _as_sorted_list(heads), _as_sorted_list(tails)

    if isinstance(pattern, (list, tuple)) and len(pattern) >= 2:
        return _as_sorted_list(pattern[0]), _as_sorted_list(pattern[1])

    return [], []


def _get_relation_constraints(schema: dict) -> dict:
    """Read relation constraints from several schema naming conventions."""
    return (
        schema.get("relation_constraints")
        or schema.get("allowed_patterns")
        or schema.get("constraints")
        or {}
    )


def _iter_relation_types(schema: dict) -> list[str]:
    relation_types = _as_sorted_list(schema.get("relation_types"))
    constraints = _get_relation_constraints(schema)
    triggers = schema.get("triggers", {}) or {}

    derived = set(relation_types)
    if isinstance(constraints, dict):
        derived.update(str(k) for k in constraints.keys())
    if isinstance(triggers, dict):
        derived.update(str(k) for k in triggers.keys())
    return sorted(derived)


def _pattern_to_display(pattern: dict, rel: str) -> str:
    """Format one exact pattern record for prompt display."""
    head = str(pattern.get("head", "")).strip()
    tail = str(pattern.get("tail", "")).strip()
    if not head or not tail:
        return ""
    count = pattern.get("count", None)
    status = pattern.get("status", "")
    suffix = ""
    if count is not None and int(count or 0) > 0:
        suffix = f" ({int(count)}; {status})" if status else f" ({int(count)})"
    elif status:
        suffix = f" ({status})"
    return f"{head} -> {tail}{suffix}"


def _get_relation_patterns(schema: dict, rel: str) -> list[dict]:
    """Read canonical frequency-aware relation patterns if available."""
    rel_patterns = schema.get("relation_patterns") or {}
    entry = rel_patterns.get(rel) or rel_patterns.get(str(rel).upper()) or {}
    patterns = entry.get("patterns", []) if isinstance(entry, dict) else []
    return [p for p in patterns if isinstance(p, dict)]


def format_relation_schema(schema: dict) -> str:
    """Format relation schema priors for prompt injection.

    For MGBIE/SPRD, relation labels are hard constraints, while concrete
    head_type-relation-tail_type combinations are frequency-aware priors. The
    prompt should therefore show common patterns without implying that rare
    observed combinations are impossible.
    """
    if not schema:
        return ""

    constraints = _get_relation_constraints(schema)
    triggers = schema.get("triggers", {}) or {}
    policy = schema.get("schema_policy", {}) or {}
    top_k = int(policy.get("prompt_top_k", 10) or 10)
    lines: list[str] = []

    for rel in _iter_relation_types(schema):
        canonical_patterns = _get_relation_patterns(schema, rel)
        pattern_strs: list[str] = []

        if canonical_patterns:
            # Show only the most frequent/common patterns. Dumping all 180 combos
            # makes prompts too long and encourages brittle memorization.
            sorted_patterns = sorted(
                canonical_patterns,
                key=lambda p: (-int(p.get("count", 0) or 0), str(p.get("head", "")), str(p.get("tail", ""))),
            )
            for p in sorted_patterns[:top_k]:
                s = _pattern_to_display(p, rel)
                if s:
                    pattern_strs.append(s)
            total_patterns = len(sorted_patterns)
            if total_patterns > top_k:
                pattern_strs.append(f"... plus {total_patterns - top_k} rare/observed patterns")
        else:
            raw_patterns = constraints.get(rel, []) if isinstance(constraints, dict) else []
            if isinstance(raw_patterns, dict):
                raw_patterns = [raw_patterns]
            for pattern in raw_patterns or []:
                heads, tails = _normalize_pattern(pattern)
                if heads and tails:
                    pattern_strs.append(f"{'/'.join(heads)} -> {'/'.join(tails)}")

        trigger_words = _as_sorted_list(triggers.get(rel)) if isinstance(triggers, dict) else []
        line = f"{rel}: common schema priors: {'; '.join(pattern_strs) if pattern_strs else 'label-only'}"
        if trigger_words:
            line += f" | typical triggers: {', '.join(trigger_words)}"
        line += " | policy: relation label is hard; listed patterns are priors, and rare observed patterns may be valid only with explicit textual support."
        lines.append(line)

    return "\n".join(lines)

def format_entity_types(schema: dict) -> str:
    entity_types = schema.get("entity_types", {})
    lines = []

    if isinstance(entity_types, dict):
        for label, info in entity_types.items():
            if isinstance(info, dict):
                name = info.get("name", "")
                desc = info.get("desc", "")
                examples = info.get("examples", [])
                line = f"{label}: {name} - {desc}"
                if examples:
                    line += f" Examples: {', '.join(map(str, examples[:12]))}"
                lines.append(line)
            else:
                lines.append(str(label))
    else:
        lines = sorted(map(str, entity_types))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module A: schema-aware evidence distillation
# ---------------------------------------------------------------------------

SCHEMA_EVIDENCE_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural and biological breeding domain.

Task: Given a text and its gold-annotated entities, generate IE-specific structured evidence for each gold entity.

Text:
{text}

Gold entities:
{linearized}

Allowed entity types:
{entity_types_description}

BM-specific rule:
- BM includes both breeding operations and genetic/statistical analysis methods.
- Treat GWAS, genome-wide association study, LD/linkage disequilibrium, genetic structure,
  population structure, clustering, phylogeny, PCA, kinship analysis, haplotype analysis,
  QTL mapping, association mapping, genome scan, and marker-assisted selection as valid BM
  candidates when the span is explicitly present in the text.
- Do not mark these spans as wrong_type only because they are computational, statistical,
  or analytical methods.
- For NER evidence, [EVIDENCE_SPAN] must be the exact entity span, not the whole sentence;
  put surrounding words in [CONTEXT_TRIGGER].

Output rules:
- Output exactly one block for each gold entity, in the same order as the gold list.
- Copy the entity text and type exactly from the gold list.
- Do not add, remove, merge, split, or rename entities.
- Evidence must be grounded in the text. Do not use generic chain-of-thought.
- Do not use markdown bullets, tables, code fences, or extra headings.

For each gold entity, use exactly this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[EVIDENCE_SPAN] <exact continuous span from text where this entity appears>
[CONTEXT_TRIGGER] <surrounding words or phrases that signal this entity type>
[BOUNDARY_REASON] <why this span boundary is correct>
[SCHEMA_NOTE] <brief domain/schema justification for this type>
""",

    "re": """You are an expert relation extractor in the agricultural and biological breeding domain.

Task: Given a text and its gold-annotated relation triples, generate IE-specific structured evidence for each gold triple.

Text:
{text}

Gold triples:
{linearized}

Allowed entity types:
{entity_types_flat}

Allowed relation types and schema priors:
{schema_description}

Output rules:
- Output exactly one block for each gold triple, in the same order as the gold list.
- Copy head, relation, tail, and entity types exactly from the gold list.
- Do not add, remove, merge, split, or rename triples.
- Evidence must cite the shortest sentence/span that supports the relation.
- Schema prior/commonality alone is not enough: the text must explicitly support the relation.
- Do not use markdown bullets, tables, code fences, or extra headings.

For each gold triple, use exactly this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[EVIDENCE_SENTENCE] <exact sentence or span from text supporting this relation>
[TRIGGER] <key word or phrase that signals this relation>
[SCHEMA] <head_type>-<relation>-<tail_type>; schema status/commonality and brief justification
[HEAD_ROLE] <role of the subject in this relation>
[TAIL_ROLE] <role of the object in this relation>
""",
}


# ---------------------------------------------------------------------------
# Module B: discriminative verification prompts
# ---------------------------------------------------------------------------

VERIFICATION_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural and biological breeding domain.

Task: Verify whether each candidate entity annotation is correct.

Text:
{text}

Candidate entities to verify:
{candidates}

BM-specific rule:
- BM includes both breeding operations and genetic/statistical analysis methods.
- Treat GWAS, genome-wide association study, LD/linkage disequilibrium, genetic structure,
  population structure, clustering, phylogeny, PCA, kinship analysis, haplotype analysis,
  QTL mapping, association mapping, genome scan, and marker-assisted selection as valid BM
  candidates when the span is explicitly present in the text.
- Do not mark these spans as wrong_type only because they are computational, statistical,
  or analytical methods.
- For NER evidence, [EVIDENCE_SPAN] must be the exact entity span, not the whole sentence;
  put surrounding words in [CONTEXT_TRIGGER].

Decision rule:
A candidate is [SUPPORTED] Yes only if BOTH conditions hold:
1. The candidate entity text appears as an exact contiguous span in the text.
2. The candidate entity type correctly describes that span in this context.

Use [SUPPORTED] No when:
- the text appears but the type is wrong -> [ERROR_TYPE] wrong_type
- the text is not an exact contiguous span -> [ERROR_TYPE] hallucinated
- the proposed boundary is incomplete or over-extended -> [ERROR_TYPE] wrong_boundary
- the context is insufficient to assign the proposed type -> [ERROR_TYPE] ambiguous

Output rules:
- Output exactly one block per candidate, in the same order as the candidate list.
- Copy candidate text and type exactly from the candidate line.
- Do not add new candidates.
- Do not use markdown bullets, tables, code fences, or extra headings.

For each candidate, use exactly this format:

[ENTITY] <candidate entity text>
[TYPE] <candidate entity type>
[SUPPORTED] <Yes or No>
[EVIDENCE] <exact span from text, or "not found">
[ERROR_TYPE] <none / wrong_boundary / wrong_type / hallucinated / ambiguous>
""",

    "re": """You are an expert relation extractor in the agricultural and biological breeding domain.

Task: Verify whether each candidate relation triple is correct.

Text:
{text}

Candidate triples to verify:
{candidates}

Allowed relation types and schema priors:
{schema_description}

Decision rule:
A candidate triple is [SUPPORTED] Yes only if ALL conditions hold:
1. The head and tail entity texts appear in the text.
2. The head_type and tail_type are correct in context.
3. The relation label is allowed and the head_type-relation-tail_type combination is not schema-impossible. Rare observed combinations require explicit textual support.
4. The text explicitly states the proposed relation between this exact head and tail.

Important:
- Schema prior/commonality is not sufficient; explicit textual support is required.
- Entity co-occurrence is not sufficient.
- If the pair exists but the relation type is wrong, use [ERROR_TYPE] wrong_relation.
- Use [ERROR_TYPE] schema_violation only for invalid labels or truly unseen/schema-impossible type combinations; do not reject rare observed combinations solely because they are uncommon.
- If the text does not explicitly state the relation, use [ERROR_TYPE] unsupported.
- If either entity is not found in the text, use [ERROR_TYPE] hallucinated.

Output rules:
- Output exactly one block per candidate, in the same order as the candidate list.
- Copy candidate head, relation, tail, head_type, and tail_type exactly from the candidate line.
- Do not add new triples.
- Do not use markdown bullets, tables, code fences, or extra headings.

For each candidate triple, use exactly this format:

[HEAD] <candidate subject> ([TYPE] <candidate head_type>)
[RELATION] <candidate relation>
[TAIL] <candidate object> ([TYPE] <candidate tail_type>)
[SUPPORTED] <Yes or No>
[EVIDENCE] <exact sentence/span supporting this, or "not supported">
[SCHEMA_VALID] <Yes or No>
[SCHEMA_STATUS] <core / observed / rare / prior / label_only / unseen / invalid>
[ERROR_TYPE] <none / wrong_relation / wrong_type / schema_violation / hallucinated / unsupported>
""",
}


# ---------------------------------------------------------------------------
# Hard-negative explanation prompts
# ---------------------------------------------------------------------------

HARD_NEGATIVE_SCHEMA_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural and biological breeding domain.

Task: Given a text and a wrong entity annotation, explain why it is incorrect.

Text:
{text}

Wrong annotation:
[E] {entity_text} [T] {entity_type}

Correct annotations:
{correct_answer}

Write 1-2 concise sentences. Focus on the specific error: wrong type, wrong boundary, or unsupported/hallucinated span. Do not introduce new labels.

Explanation:""",

    "re": """You are an expert relation extractor in the agricultural and biological breeding domain.

Task: Given a text and a wrong relation triple, explain why it is incorrect.

Text:
{text}

Wrong triple:
[H] {head} [T] {head_type} [R] {relation} [O] {tail} [T] {tail_type}

Correct triples:
{correct_answer}

Write 1-2 concise sentences. Focus on whether the error is wrong_relation, schema_violation, direction error, wrong entity pair, or unsupported by the text. Do not introduce new triples.

Explanation:""",
}


# ---------------------------------------------------------------------------
# Module D: candidate discovery prompts
# ---------------------------------------------------------------------------

CANDIDATE_DISCOVERY_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural and biological breeding domain.

Task: Extract all text-supported entities from the text and provide structured evidence.

Text:
{text}

Allowed entity types:
{entity_types_description}

BM-specific rule:
- BM includes both breeding operations and genetic/statistical analysis methods.
- Treat GWAS, genome-wide association study, LD/linkage disequilibrium, genetic structure,
  population structure, clustering, phylogeny, PCA, kinship analysis, haplotype analysis,
  QTL mapping, association mapping, genome scan, and marker-assisted selection as valid BM
  candidates when the span is explicitly present in the text.
- Do not mark these spans as wrong_type only because they are computational, statistical,
  or analytical methods.
- For NER evidence, [EVIDENCE_SPAN] must be the exact entity span, not the whole sentence;
  put surrounding words in [CONTEXT_TRIGGER].

Extraction rules:
- Extract only exact contiguous spans from the text.
- Assign only allowed entity types.
- Prefer complete entity names over partial spans.
- Do not invent entities or normalize names that do not appear in the text.
- If no valid entity is found, output exactly: [NO_ENTITY]
- Do not use markdown bullets, tables, code fences, or extra headings.

For each entity, use exactly this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[EVIDENCE_SPAN] <exact span from text>
[CONTEXT_TRIGGER] <surrounding keywords that signal this entity>
[CONFIDENCE] <high / medium / low>
""",

    "re": """You are an expert relation extractor in the agricultural and biological breeding domain.

Task: Extract all text-supported relation triples from the text and provide structured evidence.

Text:
{text}

Allowed entity types:
{entity_types_flat}

Allowed relation types and schema priors:
{schema_description}

Extraction rules:
- Extract only relations explicitly supported by the text.
- Both head and tail entity texts must appear in the text.
- The relation label must be allowed. Use common schema priors as guidance, but allow rare observed patterns only when the text explicitly supports them.
- Entity co-occurrence is not enough; there must be a relation trigger or clear statement.
- Do not invent relations or normalize entity names that do not appear in the text.
- If no valid relation is found, output exactly: [NO_RELATION]
- Do not use markdown bullets, tables, code fences, or extra headings.

For each relation triple, use exactly this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[EVIDENCE_SENTENCE] <exact sentence/span supporting this>
[TRIGGER] <key word or phrase signaling this relation>
[SCHEMA] <head_type>-<relation>-<tail_type>; schema status/commonality and brief justification
[CONFIDENCE] <high / medium / low>
""",
}
