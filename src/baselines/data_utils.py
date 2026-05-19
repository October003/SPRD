"""Data utilities for baseline models: BIO tag conversion, dataset loading."""

import json
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple


# Entity type labels (BIO scheme)
ENTITY_TYPES = ["CROP", "VAR", "TRT", "GST", "GENE", "QTL", "MRK", "CHR", "BM", "CROSS", "ABS", "BIS"]
BIO_LABELS = ["O"]
for t in ENTITY_TYPES:
    BIO_LABELS.append(f"B-{t}")
    BIO_LABELS.append(f"I-{t}")
LABEL2ID = {l: i for i, l in enumerate(BIO_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(BIO_LABELS)}


def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def char_to_bio(text: str, entities: List[Dict]) -> List[str]:
    """Convert character-level entity annotations to BIO token-level labels.

    Uses simple whitespace tokenization to match entity spans.
    """
    tokens = text.split()
    bio_labels = ["O"] * len(tokens)

    # Build char-to-token mapping
    char_to_token = []
    pos = 0
    for i, token in enumerate(tokens):
        start = text.find(token, pos)
        if start == -1:
            start = pos
        for _ in range(len(token)):
            char_to_token.append(i)
        pos = start + len(token)
        # Account for whitespace
        while pos < len(text) and text[pos] == ' ':
            char_to_token.append(-1)  # whitespace
            pos += 1

    for ent in entities:
        ent_start = ent["start"]
        ent_end = ent["end"]
        ent_label = ent["label"]

        # Find token indices
        token_start = None
        token_end = None
        for c in range(ent_start, min(ent_end, len(char_to_token))):
            tid = char_to_token[c]
            if tid >= 0:
                if token_start is None:
                    token_start = tid
                token_end = tid

        if token_start is None:
            continue

        bio_labels[token_start] = f"B-{ent_label}"
        for tid in range(token_start + 1, token_end + 1):
            bio_labels[tid] = f"I-{ent_label}"

    return tokens, bio_labels


class NERDataset(Dataset):
    """Dataset for BERT-CRF NER."""

    def __init__(self, data: List[Dict], tokenizer, max_length: int = 256):
        self.samples = []
        for sample in data:
            tokens, bio_labels = char_to_bio(sample["text"], sample.get("entities", []))
            # Truncate
            tokens = tokens[:max_length - 2]  # reserve for [CLS] and [SEP]
            bio_labels = bio_labels[:max_length - 2]

            label_ids = [LABEL2ID.get(l, 0) for l in bio_labels]
            self.samples.append((tokens, label_ids, sample))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens, label_ids, sample = self.samples[idx]
        return tokens, label_ids, sample


def collate_ner(batch, tokenizer, max_length: int = 256):
    """Collate function for NER dataset with BERT tokenizer."""
    tokens_list, labels_list, samples = zip(*batch)

    # Tokenize with subword alignment
    encoding = tokenizer(
        list(tokens_list),
        is_split_into_words=True,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    # Align labels to subword tokens
    batch_labels = []
    for i, labels in enumerate(labels_list):
        word_ids = encoding.word_ids(batch_index=i)
        aligned_labels = []
        prev_word_id = None
        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)  # special tokens
            elif word_id != prev_word_id:
                aligned_labels.append(labels[word_id])
            else:
                # Subword: use I- tag if previous was B- or I-, else O
                prev_label = aligned_labels[-1]
                if prev_label > 0 and ID2LABEL[prev_label].startswith("B-"):
                    aligned_labels.append(prev_label + 1)  # B- -> I-
                elif prev_label > 0 and ID2LABEL[prev_label].startswith("I-"):
                    aligned_labels.append(prev_label)  # keep I-
                else:
                    aligned_labels.append(0)  # O
            prev_word_id = word_id

        # Pad to max_length
        while len(aligned_labels) < max_length:
            aligned_labels.append(-100)
        aligned_labels = aligned_labels[:max_length]
        batch_labels.append(aligned_labels)

    labels_tensor = torch.tensor(batch_labels, dtype=torch.long)

    # Pre-compute word_ids for each sample (needed for entity extraction in evaluate)
    batch_word_ids = []
    for i in range(len(tokens_list)):
        batch_word_ids.append(encoding.word_ids(batch_index=i))

    return encoding, labels_tensor, samples, batch_word_ids


class REDataset(Dataset):
    """Dataset for CasRel RE (pipeline mode with gold entities)."""

    def __init__(self, data: List[Dict], tokenizer, max_length: int = 256):
        self.samples = []
        for sample in data:
            if not sample.get("relations"):
                continue
            self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# Relation types
RELATION_TYPES = ["CON", "USE", "HAS", "AFF", "OCI", "LOI"]
REL2ID = {r: i for i, r in enumerate(RELATION_TYPES)}
ID2REL = {i: r for i, r in enumerate(RELATION_TYPES)}
