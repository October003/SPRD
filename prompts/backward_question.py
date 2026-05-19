BACKWARD_QUESTION_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text and a candidate entity with its type, verify whether this entity is correctly identified and typed. Provide structured verification.

Text: {text}

Candidate entity: {entity_text}
Candidate type: {entity_type}

ALLOWED entity types:
CROP - crop species or cultivars
VAR - crop varieties
TRT - treatments, traits, or experimental conditions
GST - genotypes or genetic stocks
GENE - genes or gene symbols
QTL - quantitative trait loci
MRK - molecular markers (SNPs, SSRs, etc.)
CHR - chromosomes
BM - biological methods or assays
CROSS - crosses or hybridizations
ABS - abstract concepts (yields, resistance, etc.)
BIS - biological processes or pathways

Verify and output in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <candidate type>
[MENTIONED] <Yes or No - is this entity mentioned in the text?>
[EVIDENCE] <exact span from text, or "not found">
[TYPE_CORRECT] <Yes or No - is the type assignment correct?>
[REASON] <brief explanation of verification result>
[VERDICT] <CORRECT or INCORRECT>""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Given a text and a candidate relation triple, verify whether this relation is supported by the text. Provide structured verification.

Text: {text}

Candidate triple:
Subject: {head} (type: {head_type})
Relation: {relation}
Object: {tail} (type: {tail_type})

ALLOWED entity types: CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS
ALLOWED relation types:
CON - contains or encodes
USE - uses or utilizes
HAS - has or possesses
AFF - affects or influences
OCI - co-occurs or interacts
LOI - located in or maps to

Verify and output in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[BOTH_MENTIONED] <Yes or No - are both entities mentioned in the text?>
[EVIDENCE] <exact span from text that supports or refutes this relation, or "not supported">
[RELATION_SUPPORTED] <Yes or No - does the text express this specific relation?>
[TYPE_CORRECT] <Yes or No - are both entity type assignments correct?>
[REASON] <brief explanation of verification result>
[VERDICT] <CORRECT or INCORRECT>""",
}
