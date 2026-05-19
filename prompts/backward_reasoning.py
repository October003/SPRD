BACKWARD_REASONING_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text that has been paraphrased from entity annotations, extract the entities from this text.

Text: {text}

ALLOWED entity types (use ONLY these labels):
CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS

Extract entities and output in EXACTLY this format (one entity per line):
[E] <entity text> [T] <entity type>

<Extraction>
{linearized}
</Extraction>""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Given a text that has been paraphrased from relation triples, extract the relation triples from this text.

Text: {text}

ALLOWED entity types: CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS
ALLOWED relation types: CON, USE, HAS, AFF, OCI, LOI

Extract triples and output in EXACTLY this format:
[H] <subject> [T] <subject_type> [R] <relation> [O] <object> [T] <object_type>

<Extraction>
{linearized}
</Extraction>""",
}


HARD_NEGATIVE_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text and a WRONG entity annotation (incorrect type or entity not in text), explain why this annotation is wrong.

Text: {text}

Wrong annotation: [E] {entity_text} [T] {entity_type}

This annotation is INCORRECT. Explain why in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <wrong type>
[ERROR_TYPE] <one of: NOT_MENTIONED, WRONG_TYPE, NOT_AN_ENTITY>
[EVIDENCE] <if entity exists in text, quote it; otherwise "not found in text">
[CORRECT_TYPE] <if entity exists but wrong type, what should the correct type be; otherwise "N/A">
[REASON] <why this annotation is wrong>

The correct output for this entity should be: {correct_answer}""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Given a text and a WRONG relation triple (incorrect relation, wrong types, or unsupported), explain why this triple is wrong.

Text: {text}

Wrong triple: [H] {head} [T] {head_type} [R] {relation} [O] {tail} [T] {tail_type}

This triple is INCORRECT. Explain why in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[ERROR_TYPE] <one of: HEAD_NOT_MENTIONED, TAIL_NOT_MENTIONED, NO_EVIDENCE, WRONG_RELATION, WRONG_HEAD_TYPE, WRONG_TAIL_TYPE, UNSUPPORTED>
[EVIDENCE] <relevant span from text, or "no supporting evidence">
[REASON] <why this triple is wrong, including type constraint violations if applicable>
[SUGGESTED_FIX] <how to correct this triple, or "should be removed">

The correct triples for this text are: {correct_answer}""",
}
