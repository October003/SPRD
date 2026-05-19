"""Module A: Schema-aware Evidence Distillation prompts.

IE-specific evidence format replacing generic CoT rationales.
Evidence focuses on: span boundaries, triggers, schema validity, and textual grounding.
"""

SCHEMA_EVIDENCE_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text and its gold-annotated entities, generate IE-specific structured evidence for each entity.

Text: {text}

Gold entities:
{linearized}

ALLOWED entity types:
CROP - crop species (e.g., 谷子, maize)
VAR - crop varieties/cultivars (e.g., 晋谷21号)
TRT - traits or experimental conditions (e.g., 株高, 千粒重)
GST - growth stage / phenological period (e.g., 出苗期, 拔节期)
GENE - genes or gene symbols (e.g., Waxy, Rht-B1)
QTL - quantitative trait loci (e.g., qPH3.1)
MRK - molecular markers (e.g., SSR-Xgwm20)
CHR - chromosomes (e.g., Chr1, Chr2)
BM - breeding methods (e.g., 杂交育种, 回交)
CROSS - parent lines or cross combinations (e.g., A×B)
ABS - abiotic stress (e.g., 干旱胁迫, 盐胁迫)
BIS - biotic stress (e.g., 螟虫, 蚜虫)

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

ALLOWED entity types: CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS
ALLOWED relation types and schema constraints:
CON (contains): VAR→CROP, GENE→GENE, QTL→CHR
USE (uses): VAR→BM, CROP→BM
HAS (has): VAR→TRT, VAR→ABS, CROP→TRT
AFF (affects): ABS→TRT, GENE→TRT, QTL→TRT, MRK→TRT, BIS→TRT
OCI (occurs in): TRT→GST, ABS→GST
LOI (located in): MRK→CHR, QTL→CHR, GENE→CHR, MRK→QTL, GENE→QTL

For EACH gold triple, generate structured evidence in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[EVIDENCE_SENTENCE] <exact sentence or span from text supporting this relation>
[TRIGGER] <the key word/phrase that signals this relation (e.g., "encoded by", "located on", "affects")>
[SCHEMA] <head_type>-<relation>-<tail_type> and brief justification>
[HEAD_ROLE] <role of subject in this relation context>
[TAIL_ROLE] <role of object in this relation context>

Process all triples. Do NOT add or remove any triples.""",
}


VERIFICATION_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Verify whether each candidate entity annotation is supported by the text.

Text: {text}

Candidate entities to verify:
{candidates}

For EACH candidate, determine if it is supported by the text and output in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[SUPPORTED] <Yes or No>
[EVIDENCE_SPAN] <exact span from text, or "not found">
[ERROR_TYPE] <none / wrong_boundary / wrong_type / hallucinated / ambiguous>

Process all candidates.""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Verify whether each candidate relation triple is supported by the text.

Text: {text}

Candidate triples to verify:
{candidates}

ALLOWED relation types and schema constraints:
CON: VAR→CROP, GENE→GENE, QTL→CHR
USE: VAR→BM, CROP→BM
HAS: VAR→TRT, VAR→ABS, CROP→TRT
AFF: ABS→TRT, GENE→TRT, QTL→TRT, MRK→TRT, BIS→TRT
OCI: TRT→GST, ABS→GST
LOI: MRK→CHR, QTL→CHR, GENE→CHR, MRK→QTL, GENE→QTL

For EACH candidate triple, determine if it is supported by the text and output in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[SUPPORTED] <Yes or No>
[EVIDENCE_SENTENCE] <exact sentence supporting this, or "not supported">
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
