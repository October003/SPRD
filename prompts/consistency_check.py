CONSISTENCY_CHECK_PROMPTS = {
    "ner": """You are a consistency validator for named entity recognition.

Given:
- Original text and its entity extraction
- A backward-generated text (generated from the extraction)
- An extraction from the backward text

Check if the backward extraction is consistent with the original extraction.

Original text: {original_text}
Original extraction: {original_extraction}
Backward text: {backward_text}
Backward extraction: {backward_extraction}

Rules:
1. All entities in the original must appear in the backward extraction.
2. The entity types must match.
3. Minor text differences in entity surface forms are acceptable if they refer to the same entity.

Is the backward extraction consistent with the original? Answer "True" or "False".

Answer:""",

    "re": """You are a consistency validator for relation extraction.

Given:
- Original text and its relation extraction
- A backward-generated text (generated from the extraction)
- An extraction from the backward text

Check if the backward extraction is consistent with the original extraction.

Original text: {original_text}
Original extraction: {original_extraction}
Backward text: {backward_text}
Backward extraction: {backward_extraction}

Rules:
1. All relation triples in the original must appear in the backward extraction.
2. The relation types, head types, and tail types must match.
3. Minor surface form differences are acceptable if they refer to the same entities.

Is the backward extraction consistent with the original? Answer "True" or "False".

Answer:""",
}
