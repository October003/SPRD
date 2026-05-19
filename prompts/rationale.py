RATIONALE_PROMPTS = {
    "ner": """You are an expert named entity recognizer in the agricultural/biological domain.

Given the following text and its entity annotations, explain step-by-step why each entity was identified and classified into its type.

Text: {text}
Entities: {linearized}

Provide a clear, concise reasoning chain for each entity:

Rationale:""",

    "re": """You are an expert relation extractor in the agricultural/biological domain.

Given the following text and its relation triples, explain step-by-step why each relation holds based on textual evidence.

Text: {text}
Relations: {linearized}

Provide a clear, concise reasoning chain for each relation:

Rationale:""",
}
