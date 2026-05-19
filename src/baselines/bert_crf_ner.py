"""BERT-CRF NER Baseline.

Usage:
    python -m src.baselines.bert_crf_ner --model_name bert-base-uncased --epochs 20 --lr 5e-5
    python -m src.baselines.bert_crf_ner --model_name roberta-base --epochs 20 --lr 5e-5
"""

import os
import sys
import json
import argparse
import logging
import time
from typing import List, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

# Add project root and src to path
_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, "src"))

from src.baselines.data_utils import (
    NERDataset, collate_ner, load_json, BIO_LABELS, LABEL2ID, ID2LABEL, ENTITY_TYPES
)
from src.metrics import compute_metrics_ner

logger = logging.getLogger(__name__)


class CRF(nn.Module):
    """Simple CRF layer for sequence labeling."""

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        # Transition scores: transitions[i][j] = score of transitioning from tag i to tag j
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

    def forward(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute negative log-likelihood."""
        # emissions: (batch, seq_len, num_tags)
        # tags: (batch, seq_len)
        # mask: (batch, seq_len) bool
        numerator = self._compute_score(emissions, tags, mask)
        denominator = self._compute_log_partition(emissions, mask)
        return (denominator - numerator).mean()

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        """Viterbi decoding."""
        return self._viterbi_decode(emissions, mask)

    def _compute_score(self, emissions, tags, mask):
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_len):
            emit_score = emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            trans_score = self.transitions[tags[:, i - 1], tags[:, i]]
            score += (emit_score + trans_score) * mask[:, i].float()

        # End transition
        last_idx = mask.sum(dim=1).long() - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        score += self.end_transitions[last_tags]
        return score

    def _compute_log_partition(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.shape
        # alpha[i][j] = log-sum-exp of all paths ending at position i with tag j
        alpha = self.start_transitions + emissions[:, 0]  # (batch, num_tags)

        for i in range(1, seq_len):
            emit = emissions[:, i].unsqueeze(2)  # (batch, num_tags, 1)
            trans = self.transitions.unsqueeze(0)  # (1, num_tags, num_tags)
            alpha_expand = alpha.unsqueeze(1)  # (batch, 1, num_tags)
            scores = alpha_expand + trans + emit  # (batch, num_tags, num_tags)
            new_alpha = torch.logsumexp(scores, dim=2)  # (batch, num_tags)
            # Apply mask
            mask_i = mask[:, i].unsqueeze(1).float()
            alpha = new_alpha * mask_i + alpha * (1 - mask_i)

        alpha += self.end_transitions
        return torch.logsumexp(alpha, dim=1)

    def _viterbi_decode(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.shape
        device = emissions.device

        score = self.start_transitions + emissions[:, 0]
        history = []

        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)  # (batch, num_tags, 1)
            broadcast_emit = emissions[:, i].unsqueeze(1)  # (batch, 1, num_tags)
            next_score = broadcast_score + self.transitions + broadcast_emit
            next_score, indices = next_score.max(dim=1)
            score = next_score
            history.append(indices)

        score += self.end_transitions
        _, best_last_tags = score.max(dim=1)

        # Backtrack
        best_tags_list = []
        for b in range(batch_size):
            seq_len_b = int(mask[b].sum().item())
            best_tags = [best_last_tags[b].item()]
            for hist in reversed(history[:seq_len_b - 1]):
                best_tags.append(hist[b][best_tags[-1]].item())
            best_tags.reverse()
            best_tags_list.append(best_tags)

        return best_tags_list


class BertCRF(nn.Module):
    """BERT + CRF for NER."""

    def __init__(self, model_name: str, num_tags: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_tags)
        self.crf = CRF(num_tags)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.classifier(self.dropout(outputs.last_hidden_state))

        if labels is not None:
            # Create mask for CRF (exclude -100 labels)
            crf_mask = (labels != -100) & attention_mask.bool()
            # Replace -100 with 0 for CRF computation
            crf_labels = labels.clone()
            crf_labels[crf_labels == -100] = 0
            loss = self.crf(logits, crf_labels, crf_mask)
            return loss, logits
        return logits

    def decode(self, input_ids, attention_mask):
        logits = self.forward(input_ids, attention_mask)
        mask = attention_mask.bool()
        return self.crf.decode(logits, mask)


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        encoding, labels, _, _ = batch
        encoding = {k: v.to(device) for k, v in encoding.items()}
        labels = labels.to(device)

        loss, _ = model(encoding["input_ids"], encoding["attention_mask"], labels)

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

    with torch.no_grad():
        for batch in dataloader:
            encoding, labels, samples, batch_word_ids = batch
            encoding = {k: v.to(device) for k, v in encoding.items()}

            pred_tag_ids = model.decode(encoding["input_ids"], encoding["attention_mask"])

            for i, (pred_ids, sample) in enumerate(zip(pred_tag_ids, samples)):
                word_ids = batch_word_ids[i]
                text = sample["text"]
                words = text.split()

                # Step 1: Aggregate subword predictions to word-level (use first subword's tag)
                word_tags = {}  # word_idx -> tag_id
                for token_idx, tid in enumerate(pred_ids):
                    wid = word_ids[token_idx] if token_idx < len(word_ids) else None
                    if wid is not None and wid not in word_tags:
                        word_tags[wid] = tid

                # Step 2: Extract entities from word-level BIO tags
                pred_entities = []
                current_entity = None
                for wid in range(len(words)):
                    tid = word_tags.get(wid, 0)
                    tag = ID2LABEL.get(tid, "O")

                    if tag.startswith("B-"):
                        if current_entity:
                            pred_entities.append(current_entity)
                        current_entity = {"label": tag[2:], "start_word": wid, "end_word": wid}
                    elif tag.startswith("I-") and current_entity and tag[2:] == current_entity["label"]:
                        current_entity["end_word"] = wid
                    else:
                        if current_entity:
                            pred_entities.append(current_entity)
                        current_entity = None
                if current_entity:
                    pred_entities.append(current_entity)

                # Step 3: Convert word spans to text
                for ent in pred_entities:
                    ent_text = " ".join(words[ent["start_word"]:ent["end_word"] + 1])
                    all_preds.append({"text": ent_text, "label": ent["label"]})

                all_labels.extend(sample.get("entities", []))

    # Convert to linearized string format expected by compute_metrics_ner
    pred_strs = [f"[E] {e['text']} [T] {e['label']}" for e in all_preds]
    gold_strs = [f"[E] {e['text']} [T] {e['label']}" for e in all_labels]
    results = compute_metrics_ner(
        [" ".join(pred_strs)] if pred_strs else [""],
        [" ".join(gold_strs)] if gold_strs else [""]
    )
    return results


def _extract_entity_text(text, word_ids_set):
    """Extract entity text from original text using whitespace tokenization."""
    if not word_ids_set or all(w is None for w in word_ids_set):
        return ""

    words = text.split()
    valid_ids = sorted(w for w in word_ids_set if w is not None and w < len(words))
    if not valid_ids:
        return ""

    return " ".join(words[w] for w in valid_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=16)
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

    train_dataset = NERDataset(train_data, tokenizer, args.max_length)
    val_dataset = NERDataset(val_data, tokenizer, args.max_length)
    test_dataset = NERDataset(test_data, tokenizer, args.max_length)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate_ner(b, tokenizer, args.max_length)
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        collate_fn=lambda b: collate_ner(b, tokenizer, args.max_length)
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        collate_fn=lambda b: collate_ner(b, tokenizer, args.max_length)
    )

    # Model
    model = BertCRF(args.model_name, len(BIO_LABELS)).to(device)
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
                     f"Val NER F1: {val_results.get('f1', 0):.4f} | Time: {elapsed:.1f}s")

        if val_results.get("f1", 0) > best_f1:
            best_f1 = val_results["f1"]
            torch.save(model.state_dict(), os.path.join(args.output_dir, "bert_crf_ner_best.pt"))

    # Test
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "bert_crf_ner_best.pt")))
    test_results = evaluate(model, test_loader, tokenizer, device)
    logger.info(f"Test Results: {test_results}")

    # Save results
    with open(os.path.join(args.output_dir, "bert_crf_ner_test.json"), "w") as f:
        json.dump(test_results, f, indent=2)


if __name__ == "__main__":
    main()
