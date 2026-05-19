"""CasRel RE Baseline (pipeline mode with gold entities).

CasRel: A Novel Cascade Binary Tagging Framework for Relational Triple Extraction
https://aclanthology.org/2020.acl-main.136/

Usage:
    python -m src.baselines.casrel_re --model_name bert-base-uncased --epochs 20 --lr 5e-5
"""

import os
import sys
import json
import argparse
import logging
import time
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, "src"))

from src.baselines.data_utils import load_json, RELATION_TYPES, REL2ID
from src.metrics import compute_metrics_re

logger = logging.getLogger(__name__)


class CasRelDataset(Dataset):
    """Dataset for CasRel RE with gold entities (pipeline mode)."""

    def __init__(self, data: List[Dict], tokenizer, max_length: int = 256):
        self.samples = []
        for sample in data:
            if not sample.get("relations"):
                continue
            self.samples.append(sample)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        entities = sample.get("entities", [])
        relations = sample.get("relations", [])

        # Build input: text with entity markers
        entity_str = " ".join([f"[E] {e['text']} [T] {e['label']}" for e in entities])
        input_text = f"{text} [SEP] {entity_str}"

        encoding = self.tokenizer(
            input_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # Build subject/object tag sequences for each relation
        # For simplicity, use binary tagging: for each relation type,
        # mark subject and object spans
        seq_len = self.max_length
        sub_tags = torch.zeros(len(RELATION_TYPES), seq_len, dtype=torch.float)
        obj_tags = torch.zeros(len(RELATION_TYPES), seq_len, dtype=torch.float)

        for rel in relations:
            rel_id = REL2ID.get(rel["label"], -1)
            if rel_id < 0:
                continue

            # Find subject and object token positions (approximate)
            head_text = rel["head"]
            tail_text = rel["tail"]

            # Simple approach: find in input_text and map to tokens
            head_start = input_text.find(head_text)
            tail_start = input_text.find(tail_text)

            if head_start >= 0:
                head_token_start = encoding.char_to_token(0, head_start)
                head_token_end = encoding.char_to_token(0, head_start + len(head_text) - 1)
                if head_token_start is not None and head_token_end is not None:
                    sub_tags[rel_id, head_token_start:head_token_end + 1] = 1.0

            if tail_start >= 0:
                tail_token_start = encoding.char_to_token(0, tail_start)
                tail_token_end = encoding.char_to_token(0, tail_start + len(tail_text) - 1)
                if tail_token_start is not None and tail_token_end is not None:
                    obj_tags[rel_id, tail_token_start:tail_token_end + 1] = 1.0

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "sub_tags": sub_tags,
            "obj_tags": obj_tags,
            "sample": sample,
        }


def collate_casrel(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "sub_tags": torch.stack([b["sub_tags"] for b in batch]),
        "obj_tags": torch.stack([b["obj_tags"] for b in batch]),
        "samples": [b["sample"] for b in batch],
    }


class CasRelModel(nn.Module):
    """CasRel: BERT encoder + subject/object taggers per relation type."""

    def __init__(self, model_name: str, num_relations: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)

        # Subject tagger (binary: is subject or not)
        self.sub_classifier = nn.Linear(hidden_size, 2)

        # Object taggers (one per relation type)
        self.obj_classifiers = nn.ModuleList([
            nn.Linear(hidden_size, 2) for _ in range(num_relations)
        ])

    def forward(self, input_ids, attention_mask, sub_tags=None, obj_tags=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.dropout(outputs.last_hidden_state)  # (batch, seq_len, hidden)

        # Subject predictions
        sub_logits = self.sub_classifier(hidden)  # (batch, seq_len, 2)

        # Object predictions (conditioned on subject representation)
        obj_logits_list = []
        for obj_clf in self.obj_classifiers:
            obj_logits_list.append(obj_clf(hidden))  # (batch, seq_len, 2)
        obj_logits = torch.stack(obj_logits_list, dim=2)  # (batch, seq_len, num_rel, 2)

        if sub_tags is not None and obj_tags is not None:
            # Compute loss
            mask = attention_mask.bool()

            # Subject loss
            sub_loss = nn.functional.cross_entropy(
                sub_logits[mask], sub_tags.long()[mask], reduction='mean'
            )

            # Object loss
            batch_size, seq_len, num_rel, _ = obj_logits.shape
            obj_logits_flat = obj_logits[mask].view(-1, 2)  # (N*num_rel, 2)
            obj_tags_flat = obj_tags.long()[mask].view(-1)   # (N*num_rel)
            obj_loss = nn.functional.cross_entropy(
                obj_logits_flat, obj_tags_flat, reduction='mean'
            )

            return sub_loss + obj_loss

        return sub_logits, obj_logits

    def decode(self, input_ids, attention_mask, tokenizer, threshold=0.5):
        """Decode predictions to extract relation triples."""
        self.eval()
        with torch.no_grad():
            sub_logits, obj_logits = self.forward(input_ids, attention_mask)

        sub_probs = torch.softmax(sub_logits, dim=-1)[:, :, 1]  # (batch, seq_len)
        obj_probs = torch.softmax(obj_logits, dim=-1)[:, :, :, 1]  # (batch, seq_len, num_rel)

        results = []
        for b in range(sub_probs.shape[0]):
            triples = []
            # Find subject spans
            sub_mask = sub_probs[b] > threshold
            sub_spans = self._find_spans(sub_mask, attention_mask[b])

            for sub_start, sub_end in sub_spans:
                sub_text = tokenizer.decode(input_ids[b, sub_start:sub_end + 1], skip_special_tokens=True)

                # For each relation type, find object spans
                for rel_id in range(obj_probs.shape[2]):
                    obj_mask = obj_probs[b, :, rel_id] > threshold
                    obj_spans = self._find_spans(obj_mask, attention_mask[b])

                    for obj_start, obj_end in obj_spans:
                        obj_text = tokenizer.decode(input_ids[b, obj_start:obj_end + 1], skip_special_tokens=True)
                        triples.append({
                            "head": sub_text.strip(),
                            "head_type": "UNKNOWN",
                            "label": RELATION_TYPES[rel_id],
                            "tail": obj_text.strip(),
                            "tail_type": "UNKNOWN",
                        })

            results.append(triples)
        return results

    def _find_spans(self, mask, attention_mask):
        spans = []
        in_span = False
        start = 0
        for i in range(len(mask)):
            if i >= attention_mask.sum():
                break
            if mask[i] and not in_span:
                start = i
                in_span = True
            elif not mask[i] and in_span:
                spans.append((start, i - 1))
                in_span = False
        if in_span:
            spans.append((start, int(attention_mask.sum().item()) - 1))
        return spans


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        sub_tags = batch["sub_tags"].to(device)
        obj_tags = batch["obj_tags"].to(device)

        loss = model(input_ids, attention_mask, sub_tags, obj_tags)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, tokenizer, device):
    model.eval()
    all_preds = []
    all_labels = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        samples = batch["samples"]

        pred_triples = model.decode(input_ids, attention_mask, tokenizer)

        for pred, sample in zip(pred_triples, samples):
            all_preds.extend(pred)
            all_labels.extend(sample.get("relations", []))

    # Use string matching for evaluation
    pred_strs = []
    for r in all_preds:
        pred_strs.append(f"[H] {r['head']} [T] {r.get('head_type', '')} [R] {r['label']} [O] {r['tail']} [T] {r.get('tail_type', '')}")

    gold_strs = []
    for r in all_labels:
        gold_strs.append(f"[H] {r['head']} [T] {r['head_type']} [R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}")

    from src.data_loader import parse_relations
    pred_parsed = parse_relations(" ".join(pred_strs))
    gold_parsed = parse_relations(" ".join(gold_strs))

    results = compute_metrics_re(
        [" ".join(pred_strs)],
        [" ".join(gold_strs)]
    )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--train_path", type=str, default="dataset/train.json")
    parser.add_argument("--val_path", type=str, default="dataset/val.json")
    parser.add_argument("--test_path", type=str, default="dataset/test.json")
    parser.add_argument("--output_dir", type=str, default="output_baselines")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Load data
    train_data = load_json(args.train_path)
    val_data = load_json(args.val_path)
    test_data = load_json(args.test_path)

    train_dataset = CasRelDataset(train_data, tokenizer, args.max_length)
    val_dataset = CasRelDataset(val_data, tokenizer, args.max_length)
    test_dataset = CasRelDataset(test_data, tokenizer, args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_casrel)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, collate_fn=collate_casrel)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_casrel)

    # Model
    model = CasRelModel(args.model_name, len(RELATION_TYPES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    # Training
    best_f1 = 0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_results = evaluate(model, val_loader, tokenizer, device)
        elapsed = time.time() - start

        logger.info(f"Epoch {epoch+1}/{args.epochs} | Loss: {train_loss:.4f} | "
                     f"Val RE F1: {val_results.get('f1', 0):.4f} | Time: {elapsed:.1f}s")

        if val_results.get("f1", 0) > best_f1:
            best_f1 = val_results["f1"]
            torch.save(model.state_dict(), os.path.join(args.output_dir, "casrel_re_best.pt"))

    # Test
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "casrel_re_best.pt")))
    test_results = evaluate(model, test_loader, tokenizer, device)
    logger.info(f"Test Results: {test_results}")

    with open(os.path.join(args.output_dir, "casrel_re_test.json"), "w") as f:
        json.dump(test_results, f, indent=2)


if __name__ == "__main__":
    main()
