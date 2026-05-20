"""Module A: Schema-aware Evidence Distillation prompts.

IE-specific evidence format replacing generic CoT rationales.
Evidence focuses on: span boundaries, triggers, schema validity, and textual grounding.

Schema is dynamically injected from configs/schema.yaml via format_relation_schema().
"""


def format_relation_schema(schema: dict) -> str:
    """Format relation schema for prompt injection.

    Args:
        schema: dict from schema.py with keys:
            - relation_types: set of relation type strings
            - relation_constraints: {rel: [{"head": [...], "tail": [...]}]}
            - triggers: {rel: [trigger_words]}

    Returns:
        Formatted string describing all relation types and their constraints.
    """
    lines = []
    relation_types = schema.get("relation_types", set())
    constraints = schema.get("relation_constraints", {})
    triggers = schema.get("triggers", {})

    for rel in sorted(relation_types):
        patterns = constraints.get(rel, [])
        pattern_strs = []
        for p in patterns:
            heads = "/".join(sorted(p.get("head", [])))
            tails = "/".join(sorted(p.get("tail", [])))
            pattern_strs.append(f"{heads}→{tails}")

        trigger_words = triggers.get(rel, [])
        trigger_str = ", ".join(trigger_words) if trigger_words else ""

        line = f"{rel}: {'; '.join(pattern_strs) if pattern_strs else 'unconstrained'}"
        if trigger_str:
            line += f"  triggers: [{trigger_str}]"
        lines.append(line)

    return "\n".join(lines)


def format_entity_types(schema: dict) -> str:
    """Format entity types for prompt injection.

    Args:
        schema: dict from schema.py with 'entity_types' as set or dict.

    Returns:
        Formatted string listing entity types with descriptions.
    """
    entity_types = schema.get("entity_types", set())

    # Entity type descriptions (hardcoded domain knowledge)
    ENTITY_DESCRIPTIONS = {
        "CROP": "crop species (e.g., 谷子, maize)",
        "VAR": "crop varieties/cultivars (e.g., 晋谷21号)",
        "TRT": "phenotypic, agronomic, quality, yield, morphology, resistance or physiological traits (e.g., 株高, 千粒重, 抗倒伏性)",
        "GST": "growth stage / phenological period (e.g., 出苗期, 拔节期)",
        "GENE": "genes or gene symbols (e.g., Waxy, Rht-B1)",
        "QTL": "quantitative trait loci (e.g., qPH3.1)",
        "MRK": "molecular markers (e.g., SSR-Xgwm20)",
        "CHR": "chromosomes (e.g., Chr1, Chr2)",
        "BM": "breeding methods (e.g., 杂交育种, 回交)",
        "CROSS": "parent lines or cross combinations (e.g., A×B)",
        "ABS": "abiotic stress (e.g., 干旱胁迫, 盐胁迫)",
        "BIS": "biotic stress (e.g., 螟虫, 蚜虫)",
    }

    if isinstance(entity_types, dict):
        types = sorted(entity_types.keys())
    else:
        types = sorted(entity_types)

    lines = []
    for etype in types:
        desc = ENTITY_DESCRIPTIONS.get(etype, "")
        lines.append(f"{etype} — {desc}" if desc else etype)
    return "\n".join(lines)


SCHEMA_EVIDENCE_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text and its gold-annotated entities, generate IE-specific structured evidence for each entity.

Text: {text}

Gold entities:
{linearized}

ALLOWED entity types:
{entity_types_description}

For EACH gold entity, generate structured evidence in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[EVIDENCE_SPAN] <exact continuous span from text where this entity appears>
[CONTEXT_TRIGGER] <key words/phrases in surrounding context that signal this entity type>
[BOUNDARY_REASON] <why the entity boundary is correct (e.g., "complete gene name with species prefix", "includes cultivar number suffix")>
[SCHEMA_NOTE] <brief domain knowledge justifying this type assignment>

Process all entities. Do NOT add or remove any entities.""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Given a text and its gold-annotated relation triples, generate IE-specific structured evidence for each triple.

Text: {text}

Gold triples:
{linearized}

ALLOWED entity types: {entity_types_flat}
ALLOWED relation types and schema constraints:
{schema_description}

For EACH gold triple, generate structured evidence in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[EVIDENCE_SENTENCE] <exact sentence or span from text supporting this relation>
[TRIGGER] <the key word/phrase that signals this relation (e.g., "采用", "具有", "影响", "定位于", "属于")>
[SCHEMA] <head_type>-<relation>-<tail_type> and brief justification>
[HEAD_ROLE] <role of subject in this relation context>
[TAIL_ROLE] <role of object in this relation context>

Process all triples. Do NOT add or remove any triples.""",
}


VERIFICATION_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Verify whether each candidate entity annotation is CORRECT.

Text: {text}

Candidate entities to verify:
{candidates}

CRITICAL: A candidate is "supported" ONLY IF BOTH conditions are met:
1. The entity text appears as a contiguous span in the text
2. The entity TYPE correctly describes what that span refers to

If the entity text exists in the text but the TYPE is wrong, output [SUPPORTED] No with [ERROR_TYPE] wrong_type.
If the entity text does not appear in the text, output [SUPPORTED] No with [ERROR_TYPE] hallucinated.

For EACH candidate, determine if it is supported by the text and output in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[SUPPORTED] <Yes or No>
[EVIDENCE] <exact span from text, or "not found">
[ERROR_TYPE] <none / wrong_boundary / wrong_type / hallucinated / ambiguous>

Process all candidates.""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Verify whether each candidate relation triple is CORRECT.

Text: {text}

Candidate triples to verify:
{candidates}

ALLOWED relation types and schema constraints:
{schema_description}

CRITICAL: A candidate triple is "supported" ONLY IF ALL conditions are met:
1. Both head and tail entities appear in the text
2. The text explicitly states a relationship between them
3. The RELATION TYPE correctly describes the actual relationship in the text
4. The entity types (head_type, tail_type) satisfy the schema constraints

If the entities exist but the relation type is wrong, output [SUPPORTED] No with [ERROR_TYPE] wrong_relation.
If the entity type combination violates schema, output [SUPPORTED] No with [ERROR_TYPE] schema_violation.
If the text does not state this relationship, output [SUPPORTED] No with [ERROR_TYPE] unsupported.

For EACH candidate triple, determine if it is supported by the text and output in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[SUPPORTED] <Yes or No>
[EVIDENCE] <exact sentence supporting this, or "not supported">
[SCHEMA_VALID] <Yes or No - does head_type-relation-tail_type satisfy schema constraints>
[ERROR_TYPE] <none / wrong_relation / wrong_type / schema_violation / hallucinated / unsupported>

Process all candidates.""",
}


HARD_NEGATIVE_SCHEMA_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text and a WRONG entity annotation, explain why it is incorrect.

Text: {text}

Wrong annotation: [E] {entity_text} [T] {entity_type}
Correct annotations: {correct_answer}

Explain in 1-2 sentences why the wrong annotation is incorrect, focusing on:
- Why the entity boundary is wrong, OR
- Why the entity type is wrong, OR
- Why this span is not an entity at all

Explanation:""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Given a text and a WRONG relation triple, explain why it is incorrect.

Text: {text}

Wrong triple: [H] {head} [T] {head_type} [R] {relation} [O] {tail} [T] {tail_type}
Correct triples: {correct_answer}

Explain in 1-2 sentences why the wrong triple is incorrect, focusing on:
- Why the relation type is wrong for this entity pair, OR
- Why this violates schema constraints ({head_type}-{relation}-{tail_type}), OR
- Why the text does not support this relation

Explanation:""",
}


# ============================================================
# Candidate Discovery Prompts (for Module C / Module D)
# ============================================================
# These prompts generate candidates from text + schema WITHOUT gold labels.
# Module C uses them for multi-teacher purification of discovered candidates.
# Module D uses them for candidate-level contrastive learning.

CANDIDATE_DISCOVERY_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Extract ALL entities from the text. For each entity, provide structured evidence.

Text: {text}

ALLOWED entity types:
{entity_types_description}

For EACH entity you find, output in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[EVIDENCE_SPAN] <exact span from text>
[CONTEXT_TRIGGER] <surrounding keywords that signal this entity>
[CONFIDENCE] <high / medium / low>

Extract all entities you can identify. Do NOT invent entities not supported by the text.""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Extract ALL relation triples from the text. For each triple, provide structured evidence.

Text: {text}

ALLOWED entity types: {entity_types_flat}
ALLOWED relation types and schema constraints:
{schema_description}

For EACH relation triple you find, output in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[EVIDENCE_SENTENCE] <exact sentence supporting this>
[TRIGGER] <key word/phrase signaling this relation>
[SCHEMA] <head_type>-<relation>-<tail_type> justification>
[CONFIDENCE] <high / medium / low>

Extract all relations you can identify. Do NOT invent relations not supported by the text.""",
}
