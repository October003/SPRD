FORWARD_REASONING_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Task: Given a text and its gold-annotated entities, generate structured evidence rationale for each entity.

Text: {text}

Gold entities:
{linearized}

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

For EACH gold entity, generate a structured rationale in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <entity type>
[EVIDENCE] <exact span from text where this entity appears>
[TRIGGER] <the key word/phrase that signals this entity type>
[ROLE] <the role this entity plays in the sentence (e.g., "studied organism", "measured trait", "used method")>
[SCHEMA] <why this entity type is correct based on domain knowledge>

Process all entities. Do NOT add or remove any entities. Do NOT output [E] [T] tags.""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Task: Given a text and its gold-annotated relation triples, generate structured evidence rationale for each triple.

Text: {text}

Gold triples:
{linearized}

ALLOWED entity types: CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS
ALLOWED relation types:
CON - contains or encodes
USE - uses or utilizes
HAS - has or possesses
AFF - affects or influences
OCI - co-occurs or interacts
LOI - located in or maps to

For EACH gold triple, generate a structured rationale in EXACTLY this format:

[HEAD] <subject> ([TYPE] <subject_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <object_type>)
[EVIDENCE] <exact span from text that supports this relation>
[TRIGGER] <the key word/phrase that signals this relation (e.g., "encoded by", "located on", "affects")>
[HEAD_ROLE] <role of subject in this relation>
[TAIL_ROLE] <role of object in this relation>
[SCHEMA] <why this relation type is correct based on domain knowledge and type constraints>

Process all triples. Do NOT add or remove any triples. Do NOT output [H] [R] [O] [T] tags.""",
}
