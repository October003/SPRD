import copy
import gc
import logging
import math
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Union
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Trainer

logger = logging.getLogger(__name__)


def _unwrap_generation_model(model):
    return model.module if hasattr(model, "module") else model


class QualityScorer:
    """IE-specific quality scorer for SPRD framework.

    Scores rationale quality based on:
    1. Entity coverage in rationale
    2. Relation coverage in rationale
    3. Schema validity of mentioned relations
    4. Length appropriateness
    """

    def __init__(self, schema: dict = None):
        from schema import is_schema_valid, DEFAULT_RELATION_CONSTRAINTS
        self._is_schema_valid = is_schema_valid
        self.schema = schema or {"relation_constraints": DEFAULT_RELATION_CONSTRAINTS}

    def score(self, rationale: str, entities: List[Dict] = None, relations: List[Dict] = None) -> float:
        """Compute rationale quality score (0-1)."""
        scores = []
        rationale_lower = rationale.lower()

        if entities:
            covered = sum(1 for e in entities if e['text'].lower() in rationale_lower)
            scores.append(covered / len(entities))

        if relations:
            covered = sum(1 for r in relations
                          if r['head'].lower() in rationale_lower
                          and r['tail'].lower() in rationale_lower)
            scores.append(covered / len(relations))

            # Schema validity bonus
            schema_valid = sum(
                1 for r in relations
                if self._is_schema_valid(r.get('head_type', ''), r.get('label', ''), r.get('tail_type', ''), self.schema)
            )
            scores.append(schema_valid / len(relations))

        len_score = min(len(rationale) / 50, 1.0) * (1.0 if len(rationale) < 500 else 0.8)
        scores.append(len_score)

        return sum(scores) / len(scores) if scores else 0.5


def compute_contrastive_loss(pos_loss, neg_losses, quality_scores=None, margin=0.5, beta=0.5):
    """SPRD pairwise ranking contrastive loss.

    More stable than QCRD MinMax for IE tasks.
    Uses pairwise ranking: score(text, correct) > score(text, wrong) + margin

    Args:
        pos_loss: positive sample loss (scalar)
        neg_losses: negative sample losses ([num_neg] or scalar)
        quality_scores: negative quality scores for weighting
        margin: ranking margin
        beta: negative sample weight
    """
    pos_term = pos_loss

    if neg_losses.dim() == 0:
        neg_losses = neg_losses.unsqueeze(0)

    if quality_scores is not None and len(quality_scores) > 0:
        # Quality-weighted: larger quality scores mean more informative / harder negatives.
        weights = quality_scores.float().clamp_min(0.0)
        weights = weights / (weights.sum() + 1e-8)
        neg_term = (neg_losses * weights).sum()
    else:
        neg_term = neg_losses.mean()

    # Pairwise ranking loss: push neg_loss above pos_loss by margin
    cl = torch.clamp(pos_term - neg_term + margin, min=0)
    return cl


def compute_re_contrastive_loss(
    model, tokenizer, inputs, task_types,
    positive_texts, negative_texts,
    margin=0.5, temperature=1.0,
):
    """RE-focused contrastive loss using pre-computed hard negatives.

    This is an alternative to the self-adversarial approach used in SPRDTrainer.
    Can be used when pre-computed schema-valid hard negatives are available.

    L = max(0, margin - s_pos + s_neg)
    """
    device = next(model.parameters()).device

    # Filter to RE samples only
    re_indices = [i for i, t in enumerate(task_types) if t == "re"]
    if not re_indices:
        return torch.tensor(0.0, device=device)

    # Compute scores for positive and negative samples
    pos_scores = []
    neg_scores = []

    for idx in re_indices:
        if idx < len(positive_texts) and positive_texts[idx]:
            pos_enc = tokenizer(
                positive_texts[idx], return_tensors="pt",
                max_length=256, truncation=True, padding=True,
            ).to(device)
            with torch.no_grad():
                pos_out = model(**pos_enc)
                pos_scores.append(-pos_out.loss)

        if idx < len(negative_texts) and negative_texts[idx]:
            neg_enc = tokenizer(
                negative_texts[idx], return_tensors="pt",
                max_length=256, truncation=True, padding=True,
            ).to(device)
            with torch.no_grad():
                neg_out = model(**neg_enc)
                neg_scores.append(-neg_out.loss)

    if not pos_scores or not neg_scores:
        return torch.tensor(0.0, device=device)

    pos_mean = torch.stack(pos_scores).mean()
    neg_mean = torch.stack(neg_scores).mean()

    # Pairwise ranking loss
    return torch.clamp(margin - pos_mean + neg_mean, min=0)


class CausalLMDataCollator:
    """Data collator for CausalLM models with multi-task support.

    SPRD notes:
    - Auxiliary groups are kept aligned with the original batch by inserting
      one-token all-masked dummy examples for samples that do not have that
      auxiliary task. This makes per-task slicing in SPRDTrainer safe.
    - Candidate-level contrastive pairs are collated only when both pos and neg
      sides exist; they are not sliced by task_type later.
    - Non-model metadata is preserved at the top level and never passed to the
      model forward call.
    """

    MODEL_KEYS = ("input_ids", "attention_mask", "labels")

    def __init__(self, tokenizer, mode: str = "combined", max_length: int = 2048):
        self.tokenizer = tokenizer
        self.mode = mode
        self.max_length = max_length

    def __call__(self, features, return_tensors=None):
        if self.mode == "combined":
            return self._collate_combined(features)
        return self._collate_single(features)

    def _pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    @staticmethod
    def _is_sequence(value) -> bool:
        return isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes))

    def _dummy_feature(self) -> Dict[str, List[int]]:
        pad = self._pad_token_id()
        return {
            "input_ids": [pad],
            "attention_mask": [1],
            "labels": [-100],
        }

    def _to_model_feature(self, f: Dict, prefix: str = "") -> Optional[Dict[str, List[int]]]:
        """Build a model feature from either direct fields or prefixed fields.

        prefix examples:
          ""       -> input_ids / attention_mask / labels
          "expl_"  -> expl_input_ids / expl_attention_mask / expl_labels
          "cl_pos_" -> cl_pos_input_ids / cl_pos_attention_mask / cl_pos_labels
        """
        def get(name: str):
            return f.get(f"{prefix}{name}" if prefix else name)

        input_ids = get("input_ids")
        attention_mask = get("attention_mask")
        labels = get("labels")

        if input_ids is None:
            return None

        if attention_mask is None:
            attention_mask = [1] * len(input_ids)
        if labels is None:
            labels = [-100] * len(input_ids)

        return {
            "input_ids": list(input_ids),
            "attention_mask": list(attention_mask),
            "labels": list(labels),
        }

    @staticmethod
    def _feature_has_valid_labels(feature: Optional[Dict[str, List[int]]]) -> bool:
        if not feature:
            return False
        labels = feature.get("labels")
        if labels is None:
            return False
        return any(int(x) != -100 for x in labels)

    def _collate_single(self, features):
        """Manual padding for CausalLM batches.

        Keeps only input_ids/attention_mask/labels and ignores accidental
        metadata columns. This prevents booleans/strings such as task_type or
        negative_type from reaching torch.tensor().
        """
        if not features:
            return {}

        pad_token_id = self._pad_token_id()
        clean_features = []
        for f in features:
            cf = {}
            for key in self.MODEL_KEYS:
                value = f.get(key)
                if value is None:
                    value = self._dummy_feature()[key]
                if not self._is_sequence(value):
                    value = [value]
                cf[key] = list(value)
            clean_features.append(cf)

        max_lens = {}
        for key in self.MODEL_KEYS:
            max_len = max(len(f[key]) for f in clean_features)
            if self.max_length:
                max_len = min(max_len, self.max_length)
            max_lens[key] = max_len

        batch = {}
        for key in self.MODEL_KEYS:
            pad_value = -100 if key == "labels" else (pad_token_id if key == "input_ids" else 0)
            padded = []
            for f in clean_features:
                seq = f[key][:max_lens[key]]
                if len(seq) < max_lens[key]:
                    seq = seq + [pad_value] * (max_lens[key] - len(seq))
                padded.append(seq)
            batch[key] = torch.tensor(padded, dtype=torch.long)
        return batch

    def _aligned_group(self, features: List[Dict], prefix: str) -> Optional[Dict[str, torch.Tensor]]:
        """Collate a prefixed auxiliary group while preserving batch alignment."""
        if not any(f.get(f"{prefix}input_ids") is not None for f in features):
            return None

        group = []
        for f in features:
            item = self._to_model_feature(f, prefix=prefix)
            group.append(item if item is not None else self._dummy_feature())
        return self._collate_single(group)

    def _collate_combined(self, features):
        result = {}

        # Preserve metadata for trainer-side routing. These are not model inputs.
        result["task_type"] = [f.get("task_type", "") for f in features]
        if any("is_hard_negative" in f for f in features):
            result["is_hard_negative"] = [bool(f.get("is_hard_negative", False)) for f in features]
        if any("negative_type" in f for f in features):
            result["negative_type"] = [f.get("negative_type", "") for f in features]

        # Main prediction group. Keep only model fields.
        pred_features = []
        for f in features:
            item = self._to_model_feature(f, prefix="")
            pred_features.append(item if item is not None else self._dummy_feature())
        result["pred"] = self._collate_single(pred_features)

        # Aligned auxiliary groups. Missing examples get all -100 labels.
        for prefix, out_key in [
            ("expl_", "expl"),
            ("fr_", "fr"),
            ("br_", "br"),
            ("vr_", "vr"),
            ("cl_pos_", "cl_pos"),
            ("codi_student_", "codi_student"),
        ]:
            group = self._aligned_group(features, prefix)
            if group is not None:
                result[out_key] = group

        # Self-adversarial contrastive negative group uses flat keys for backward
        # compatibility with the existing trainer implementation.
        cl_neg = self._aligned_group(features, "cl_neg_")
        if cl_neg is not None:
            result["cl_neg_input_ids"] = cl_neg["input_ids"]
            result["cl_neg_attention_mask"] = cl_neg["attention_mask"]
            result["cl_neg_labels"] = cl_neg["labels"]

        # Candidate-level contrastive pairs. Keep batch alignment across ranks by
        # inserting dummy all-masked entries for inactive samples.
        if any(f.get("cl_cand_pos_input_ids") is not None or f.get("cl_cand_neg_input_ids") is not None for f in features):
            cl_cand_pos_features = []
            cl_cand_neg_features = []
            cl_cand_quality = []
            cl_cand_task_type = []
            for f in features:
                quality = float(f.get("cl_cand_quality", 0.0))
                pos = self._to_model_feature(f, prefix="cl_cand_pos_")
                neg = self._to_model_feature(f, prefix="cl_cand_neg_")
                pos_valid = self._feature_has_valid_labels(pos)
                neg_valid = self._feature_has_valid_labels(neg)

                if quality > 0 and pos is not None and neg is not None and pos_valid and neg_valid:
                    cl_cand_pos_features.append(pos)
                    cl_cand_neg_features.append(neg)
                    cl_cand_quality.append(quality)
                else:
                    cl_cand_pos_features.append(self._dummy_feature())
                    cl_cand_neg_features.append(self._dummy_feature())
                    cl_cand_quality.append(0.0)

                cl_cand_task_type.append(f.get("task_type", ""))

            result["cl_cand_pos"] = self._collate_single(cl_cand_pos_features)
            result["cl_cand_neg"] = self._collate_single(cl_cand_neg_features)
            result["cl_cand_quality"] = torch.tensor(cl_cand_quality, dtype=torch.float)
            result["cl_cand_task_type"] = cl_cand_task_type

        return result


class LossLoggingMixin:
    """Mixin that injects trainer-side loss components into HF logs."""

    def _record_loss_log(self, **items):
        clean = {}
        for key, value in items.items():
            if value is None:
                continue
            try:
                if isinstance(value, torch.Tensor):
                    value = value.detach().float().mean().item()
                elif hasattr(value, "item"):
                    value = value.item()
                value = float(value)
                if math.isfinite(value):
                    clean[key] = value
            except Exception:
                continue
        existing = getattr(self, "_last_loss_log", {})
        if not isinstance(existing, dict):
            existing = {}
        existing.update(clean)
        self._last_loss_log = existing

    def log(self, logs, *args, **kwargs):
        extra = getattr(self, "_last_loss_log", None)
        if extra:
            for key, value in extra.items():
                logs.setdefault(key, value)
        try:
            return super().log(logs, *args, **kwargs)
        finally:
            self._last_loss_log = {}




class CausalLMTrainer(LossLoggingMixin, Trainer):
    """Trainer for CausalLM models supporting combined multi-task training."""

    def __init__(self, mode: str = "combined", alpha: float = 0.6, beta: float = 0.2,
                 gamma: float = 0.2, disable_expl_loss: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.disable_expl_loss = disable_expl_loss

    @staticmethod
    def _reduce_loss(loss):
        if hasattr(loss, "dim") and loss.dim() > 0:
            return loss.mean()
        return loss

    @staticmethod
    def _has_valid_labels(batch):
        """Check if a batch has any non -100 labels. Returns False for all-masked batches."""
        if batch is None or not isinstance(batch, dict):
            return False
        labels = batch.get("labels")
        if labels is None:
            return False
        return (labels != -100).any().item()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.mode == "combined":
            return self._loss_combined(model, inputs, return_outputs)
        else:
            # Single task
            outputs = model(**inputs)
            loss = self._reduce_loss(outputs.loss)
            if return_outputs:
                return loss, outputs
            return loss

    def _loss_combined(self, model, inputs, return_outputs):
        loss = None
        pred_outputs = None
        loss_log = {}

        if self.alpha > 0 and self._has_valid_labels(inputs.get("pred")):
            pred_outputs = model(**inputs["pred"])
            pred_loss = self._reduce_loss(pred_outputs.loss)
            loss_log["loss_pred_raw"] = pred_loss
            loss = self.alpha * pred_loss

        if self.beta > 0 and not self.disable_expl_loss and self._has_valid_labels(inputs.get("expl")):
            expl_outputs = model(**inputs["expl"])
            expl_raw = self._reduce_loss(expl_outputs.loss)
            loss_log["loss_expl_raw"] = expl_raw
            expl_loss = self.beta * expl_raw
            loss = expl_loss if loss is None else loss + expl_loss
            del expl_outputs

        reasoning_loss = None
        reasoning_count = 0
        if self._has_valid_labels(inputs.get("fr")):
            fr_outputs = model(**inputs["fr"])
            reasoning_loss = self._reduce_loss(fr_outputs.loss)
            loss_log["loss_fr_raw"] = reasoning_loss
            reasoning_count += 1
            del fr_outputs
        if self._has_valid_labels(inputs.get("br")):
            br_outputs = model(**inputs["br"])
            br_loss = self._reduce_loss(br_outputs.loss)
            loss_log["loss_br_raw"] = br_loss
            reasoning_loss = br_loss if reasoning_loss is None else reasoning_loss + br_loss
            reasoning_count += 1
            del br_outputs

        if reasoning_count > 0 and self.gamma > 0:
            reasoning_term = self.gamma * reasoning_loss / reasoning_count
            loss = reasoning_term if loss is None else loss + reasoning_term

        if self._has_valid_labels(inputs.get("vr")):
            vr_outputs = model(**inputs["vr"])
            vr_raw = self._reduce_loss(vr_outputs.loss)
            loss_log["loss_vr_raw"] = vr_raw
            vr_loss = self.gamma * vr_raw
            loss = vr_loss if loss is None else loss + vr_loss
            del vr_outputs

        if loss is None:
            loss = torch.tensor(0.0, device=next(model.parameters()).device, requires_grad=True)

        loss_log["loss_total_raw"] = loss
        self._record_loss_log(**loss_log)

        if return_outputs:
            return loss, {"pred": pred_outputs} if pred_outputs is not None else {}
        if pred_outputs is not None:
            del pred_outputs
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
        if not isinstance(inputs, dict) or "pred" not in inputs:
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

        pred_inputs = inputs["pred"]
        predict_with_generate = getattr(self.args, "predict_with_generate", True)
        if not predict_with_generate or prediction_loss_only:
            return super().prediction_step(model, pred_inputs, prediction_loss_only, ignore_keys=ignore_keys)

        has_labels = "labels" in pred_inputs
        generation_inputs = self._prepare_inputs(dict(pred_inputs))

        generation_kwargs = {
            "max_new_tokens": getattr(self.args, "generation_max_length", None) or 512,
        }
        generation_kwargs.update({k: v for k, v in gen_kwargs.items() if v is not None})

        with torch.no_grad():
            generated_tokens = _unwrap_generation_model(model).generate(
                input_ids=generation_inputs["input_ids"],
                attention_mask=generation_inputs.get("attention_mask"),
                **generation_kwargs,
            )
            # Trim prompt tokens: generate() returns [prompt + generated]
            input_len = generation_inputs["input_ids"].shape[1]
            generated_tokens = generated_tokens[:, input_len:]
            loss = None
            if has_labels:
                loss = self.compute_loss(model, inputs).detach()

        # Pad generated tokens to same length for distributed training
        max_gen_len = generated_tokens.shape[-1]
        if has_labels:
            labels = generation_inputs["labels"]
            # Pad labels to match generated length if needed
            if labels.shape[-1] < max_gen_len:
                pad_len = max_gen_len - labels.shape[-1]
                labels = torch.nn.functional.pad(labels, (0, pad_len), value=-100)
        else:
            labels = None

        return loss, generated_tokens, labels


class UIEDataCollator(DataCollatorForSeq2Seq):
    """Data collator that splits features into groups based on training mode."""

    def __init__(self, mode: str = "step_by_step", **kwargs):
        max_length = kwargs.pop("max_length", None)
        super().__init__(**kwargs)
        self.mode = mode
        self.max_length = max_length

    def __call__(self, features, return_tensors=None):
        if self.mode == "step_by_step":
            return self._collate_step_by_step(features, return_tensors)
        elif self.mode == "revthink":
            return self._collate_revthink(features, return_tensors)
        elif self.mode == "combined":
            return self._collate_combined(features, return_tensors)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _call_base_collator(self, features, return_tensors):
        return super().__call__(features, return_tensors=return_tensors)

    def _collate_step_by_step(self, features, return_tensors):
        df = pd.DataFrame(features)
        pred_cols = [c for c in df.columns if c not in ("aux_labels", "expl_input_ids", "expl_attention_mask")]
        expl_cols_map = {"aux_labels": "labels", "expl_input_ids": "input_ids", "expl_attention_mask": "attention_mask"}
        expl_df = df[["aux_labels", "expl_input_ids", "expl_attention_mask"]].rename(columns=expl_cols_map)

        pred_features = df[pred_cols].to_dict("records")
        expl_features = expl_df.to_dict("records")

        pred_batch = self._call_base_collator(pred_features, return_tensors)
        expl_batch = self._call_base_collator(expl_features, return_tensors)
        return {"pred": pred_batch, "expl": expl_batch}

    def _collate_revthink(self, features, return_tensors):
        df = pd.DataFrame(features)
        fr_cols = [c for c in df.columns if not c.startswith(("bq_", "br_"))]
        bq_cols_map = {"bq_input_ids": "input_ids", "bq_attention_mask": "attention_mask", "bq_labels": "labels"}
        br_cols_map = {"br_input_ids": "input_ids", "br_attention_mask": "attention_mask", "br_labels": "labels"}

        bq_cols = [c for c in df.columns if c.startswith("bq_")]
        br_cols = [c for c in df.columns if c.startswith("br_")]

        fr_features = df[fr_cols].to_dict("records")
        bq_features = df[bq_cols].rename(columns=bq_cols_map).to_dict("records") if bq_cols else []
        br_features = df[br_cols].rename(columns=br_cols_map).to_dict("records") if br_cols else []

        fr_batch = self._call_base_collator(fr_features, return_tensors)
        result = {"fr": fr_batch}
        if bq_features:
            result["bq"] = self._call_base_collator(bq_features, return_tensors)
        if br_features:
            result["br"] = self._call_base_collator(br_features, return_tensors)
        return result

    def _collate_combined(self, features, return_tensors):
        df = pd.DataFrame(features)
        result = {}

        # pred group: 只保留 predict 任务的字段，排除所有辅助任务字段
        pred_cols = [c for c in df.columns if not c.startswith((
            "expl_", "fr_", "br_", "vr_", "cl_pos_", "cl_neg_", "codi_student_", "aux_", "task_type"
        ))]
        pred_features = df[pred_cols].to_dict("records")
        result["pred"] = self._call_base_collator(pred_features, return_tensors)

        # expl group
        if "aux_labels" in df.columns:
            expl_cols_map = {"aux_labels": "labels", "expl_input_ids": "input_ids", "expl_attention_mask": "attention_mask"}
            expl_df = df[["aux_labels", "expl_input_ids", "expl_attention_mask"]].rename(columns=expl_cols_map)
            result["expl"] = self._call_base_collator(expl_df.to_dict("records"), return_tensors)

        # fr group
        if "fr_input_ids" in df.columns:
            fr_cols_map = {"fr_input_ids": "input_ids", "fr_attention_mask": "attention_mask", "fr_labels": "labels"}
            fr_cols = [c for c in df.columns if c.startswith("fr_")]
            fr_df = df[fr_cols].rename(columns=fr_cols_map)
            result["fr"] = self._call_base_collator(fr_df.to_dict("records"), return_tensors)

        # br group
        if "br_input_ids" in df.columns:
            br_cols_map = {"br_input_ids": "input_ids", "br_attention_mask": "attention_mask", "br_labels": "labels"}
            br_cols = [c for c in df.columns if c.startswith("br_")]
            br_df = df[br_cols].rename(columns=br_cols_map)
            result["br"] = self._call_base_collator(br_df.to_dict("records"), return_tensors)

        # verify group (Module B): verify_input → verify_target
        if "vr_input_ids" in df.columns:
            vr_cols_map = {"vr_input_ids": "input_ids", "vr_attention_mask": "attention_mask", "vr_labels": "labels"}
            vr_df = df[["vr_input_ids", "vr_attention_mask", "vr_labels"]].rename(columns=vr_cols_map)
            result["vr"] = self._call_base_collator(vr_df.to_dict("records"), return_tensors)

        # contrastive positive group
        if "cl_pos_input_ids" in df.columns:
            cl_pos_map = {"cl_pos_input_ids": "input_ids", "cl_pos_attention_mask": "attention_mask", "cl_pos_labels": "labels"}
            cl_pos_df = df[["cl_pos_input_ids", "cl_pos_attention_mask", "cl_pos_labels"]].rename(columns=cl_pos_map)
            result["cl_pos"] = self._call_base_collator(cl_pos_df.to_dict("records"), return_tensors)

        # contrastive negative (input for self-adversarial generation)
        if "cl_neg_input_ids" in df.columns:
            cl_neg_map = {"cl_neg_input_ids": "input_ids", "cl_neg_attention_mask": "attention_mask", "cl_neg_labels": "labels"}
            cl_neg_df = df[["cl_neg_input_ids", "cl_neg_attention_mask", "cl_neg_labels"]].rename(columns=cl_neg_map)
            cl_neg_collated = self._call_base_collator(cl_neg_df.to_dict("records"), return_tensors)
            result["cl_neg_input_ids"] = cl_neg_collated["input_ids"]
            result["cl_neg_attention_mask"] = cl_neg_collated["attention_mask"]
            result["cl_neg_labels"] = cl_neg_collated["labels"]

        # codi student group
        if "codi_student_input_ids" in df.columns:
            codi_map = {"codi_student_input_ids": "input_ids", "codi_student_attention_mask": "attention_mask", "codi_student_labels": "labels"}
            codi_df = df[["codi_student_input_ids", "codi_student_attention_mask", "codi_student_labels"]].rename(columns=codi_map)
            result["codi_student"] = self._call_base_collator(codi_df.to_dict("records"), return_tensors)

        return result


class ContrastiveTrainer(CausalLMTrainer):
    """支持 QCRD 风格对比学习的 Trainer。"""

    def __init__(self, contrastive_enabled=False, contrastive_lambda=0.1,
                 contrastive_margin=0.5, contrastive_temperature=1.5,
                 contrastive_sample_interval=500, schema=None, **kwargs):
        super().__init__(**kwargs)
        self.contrastive_enabled = contrastive_enabled
        self.contrastive_lambda = contrastive_lambda
        self.contrastive_margin = contrastive_margin
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_sample_interval = contrastive_sample_interval
        self.student_snapshots = []
        self.quality_scorer = QualityScorer(schema=schema)

    @property
    def _tok(self):
        return self.processing_class if hasattr(self, 'processing_class') else self.tokenizer

    def _get_raw_model(self):
        """获取去除 DDP 包装后的原始模型。"""
        raw_model = self.model
        while hasattr(raw_model, "module"):
            raw_model = raw_model.module
        return raw_model

    def _save_snapshot(self):
        """保存当前 LoRA adapter 快照到 CPU 用于自对抗。"""
        raw_model = self._get_raw_model()
        # 只拷贝 adapter 权重，基座模型冻结不变，节省显存且不干扰 DDP
        adapter_state = {k: v.cpu().clone() for k, v in raw_model.named_parameters() if v.requires_grad}
        self.student_snapshots.append(adapter_state)
        if len(self.student_snapshots) > 2:
            self.student_snapshots.pop(0)

    def _generate_negative(self, input_ids, attention_mask):
        """用早期学生模型高温采样生成负样本。

        通过临时替换 LoRA adapter 权重实现，避免移动整个 DDP 模型。
        """
        if not self.student_snapshots:
            return None

        snapshot_state = self.student_snapshots[0]
        raw_model = self._get_raw_model()

        # 保存当前 adapter 权重
        current_state = {k: v.data.clone() for k, v in raw_model.named_parameters() if v.requires_grad}

        try:
            # 加载快照 adapter 权重
            with torch.no_grad():
                for k, v in raw_model.named_parameters():
                    if v.requires_grad and k in snapshot_state:
                        v.data.copy_(snapshot_state[k].to(v.device))

            with torch.no_grad():
                generated = _unwrap_generation_model(self.model).generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    temperature=self.contrastive_temperature,
                    do_sample=True,
                    max_new_tokens=256,
                    pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
                )
        except Exception:
            generated = None
        finally:
            # 恢复当前 adapter 权重
            with torch.no_grad():
                for k, v in raw_model.named_parameters():
                    if v.requires_grad and k in current_state:
                        v.data.copy_(current_state[k])

        return generated

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if not self.contrastive_enabled:
            return super().compute_loss(model, inputs, return_outputs, **kwargs)

        if self.state.global_step > 0 and self.state.global_step % self.contrastive_sample_interval == 0:
            self._save_snapshot()

        loss = super().compute_loss(model, inputs, return_outputs=False, **kwargs)

        if self.student_snapshots and "cl_pos" in inputs:
            cl_loss = self._compute_contrastive_loss(model, inputs)
            loss = loss + self.contrastive_lambda * cl_loss

        if return_outputs:
            return loss, {}
        return loss

    def _compute_contrastive_loss(self, model, inputs):
        """计算对比损失。"""
        pos_inputs = inputs["cl_pos"]
        pos_outputs = model(**pos_inputs)
        pos_loss = self._reduce_loss(pos_outputs.loss)
        del pos_outputs

        neg_input_ids = inputs.get("cl_neg_input_ids")
        neg_attention_mask = inputs.get("cl_neg_attention_mask")
        neg_labels = inputs.get("cl_neg_labels")

        if neg_input_ids is None or neg_labels is None:
            return pos_loss

        neg_generated = self._generate_negative(neg_input_ids, neg_attention_mask)

        if neg_generated is not None:
            input_len = neg_input_ids.shape[1]
            gen_len = neg_generated.shape[1]

            # Labels: mask input part, use generated tokens as targets
            # model.forward() handles the shift internally
            neg_cl_labels = neg_generated.clone()
            neg_cl_labels[:, :input_len] = -100

            neg_outputs = model(
                input_ids=neg_generated,
                attention_mask=torch.ones_like(neg_generated),
                labels=neg_cl_labels
            )
            neg_loss = self._reduce_loss(neg_outputs.loss)
            del neg_outputs
        else:
            neg_loss = pos_loss.new_zeros(())

        return compute_contrastive_loss(
            pos_loss, neg_loss.unsqueeze(0),
            margin=self.contrastive_margin
        )


class CODITrainer(ContrastiveTrainer):
    """支持 CODI 隐空间推理 + 对比学习的 Trainer。"""

    def __init__(self, codi_enabled=False, codi_num_thoughts=6,
                 codi_lambda=0.5, codi_teacher_weight=0.5,
                 codi_student_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        self.codi_enabled = codi_enabled
        self.codi_num_thoughts = codi_num_thoughts
        self.codi_lambda = codi_lambda
        self.codi_teacher_weight = codi_teacher_weight
        self.codi_student_weight = codi_student_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if not self.codi_enabled:
            return super().compute_loss(model, inputs, return_outputs, **kwargs)

        # 1. 主任务损失 (predict + explain + forward + backward + contrastive)
        main_loss = super().compute_loss(model, inputs, return_outputs=False, **kwargs)

        # 2. CODI 损失
        codi_loss = self._compute_codi_loss(model, inputs)
        loss = main_loss + self.codi_lambda * codi_loss

        if return_outputs:
            return loss, {}
        return loss

    def _find_last_layer(self, model):
        """查找模型的最后一层，支持多种架构 (含 PEFT 多层嵌套)。

        PEFT Qwen2.5 路径: PeftModel -> .base_model(LoraModel) -> .model(Qwen2ForCausalLM) -> .model(Qwen2Model) -> .layers
        """
        raw_model = model
        while hasattr(raw_model, "module"):
            raw_model = raw_model.module

        # 显式检查已知路径，避免 BFS 中 getattr 的不确定性
        layer_attrs = ("layers", "h", "block")
        sub_attrs = ("model", "base_model", "transformer")

        # 收集所有要检查的子模型
        to_check = [raw_model]
        for sub1 in sub_attrs:
            child1 = getattr(raw_model, sub1, None)
            if child1 is not None:
                to_check.append(child1)
                for sub2 in sub_attrs:
                    child2 = getattr(child1, sub2, None)
                    if child2 is not None:
                        to_check.append(child2)
                        for sub3 in sub_attrs:
                            child3 = getattr(child2, sub3, None)
                            if child3 is not None:
                                to_check.append(child3)
                                for sub4 in sub_attrs:
                                    child4 = getattr(child3, sub4, None)
                                    if child4 is not None:
                                        to_check.append(child4)

        # 去重并查找 layers
        seen = set()
        for sub_model in to_check:
            mid = id(sub_model)
            if mid in seen:
                continue
            seen.add(mid)
            for attr in layer_attrs:
                if hasattr(sub_model, attr):
                    return getattr(sub_model, attr)
            if hasattr(sub_model, "encoder") and hasattr(sub_model.encoder, "block"):
                return sub_model.encoder.block

        return None

    def _compute_codi_loss(self, model, inputs):
        """计算 CODI 蒸馏损失。

        Teacher: fr 任务 (forward_reasoning -> 显式 CoT)
        Student: codi_student 任务 (text + <bot> + thoughts + <eot> -> linearized)
        蒸馏: 在 <eot> 位置对齐 teacher/student 所有层隐藏状态
        """
        device = self.args.device

        if "fr" not in inputs:
            return torch.tensor(0.0, device=device)

        # 用 hooks 捕获隐藏状态，避免 output_hidden_states 与 gradient_checkpointing 冲突
        layers = self._find_last_layer(model)

        captured_teacher_hidden = [None]
        captured_student_hidden = [None]

        def _hook_teacher(module, input, output):
            if isinstance(output, tuple) and len(output) > 0:
                captured_teacher_hidden[0] = output[0].detach()

        def _hook_student(module, input, output):
            if isinstance(output, tuple) and len(output) > 0:
                captured_student_hidden[0] = output[0]

        # Teacher forward (复用 fr 任务)
        teacher_inputs = inputs["fr"]
        hook_handle = None
        if layers is not None:
            hook_handle = layers[-1].register_forward_hook(_hook_teacher)
        else:
            logger.warning("CODI: Could not find model layers for hook registration. KD loss will be 0.")

        teacher_outputs = model(**teacher_inputs)
        teacher_loss = self._reduce_loss(teacher_outputs.loss)

        if hook_handle is not None:
            hook_handle.remove()

        if "codi_student" not in inputs:
            del teacher_outputs
            return self.codi_teacher_weight * teacher_loss

        # Student forward
        student_inputs = inputs["codi_student"]
        hook_handle = None
        if layers is not None:
            hook_handle = layers[-1].register_forward_hook(_hook_student)

        student_outputs = model(**student_inputs)
        student_loss = self._reduce_loss(student_outputs.loss)

        if hook_handle is not None:
            hook_handle.remove()

        # 蒸馏损失: 在 <eot> 位置对齐隐藏状态
        eot_token_id = self._tok.convert_tokens_to_ids("<eot>")
        if (eot_token_id is None or
            captured_teacher_hidden[0] is None or
            captured_student_hidden[0] is None):
            kd_loss = torch.tensor(0.0, device=device)
        else:
            student_input_ids = student_inputs["input_ids"]
            has_eot = (student_input_ids == eot_token_id).any(dim=1)

            if not has_eot.all():
                kd_loss = torch.tensor(0.0, device=device)
            else:
                eot_positions = (student_input_ids == eot_token_id).int().argmax(dim=1)

                # Teacher: 序列末尾位置
                teacher_mask = teacher_inputs["attention_mask"]
                teacher_last_pos = teacher_mask.sum(dim=1) - 1

                batch_size = captured_teacher_hidden[0].size(0)
                hidden_device = captured_teacher_hidden[0].device
                arange = torch.arange(batch_size, device=hidden_device)

                t_hidden = captured_teacher_hidden[0][arange, teacher_last_pos]
                s_hidden = captured_student_hidden[0][arange, eot_positions]

                kd_loss = F.l1_loss(s_hidden, t_hidden.detach())

        del teacher_outputs, student_outputs

        return self.codi_teacher_weight * teacher_loss + self.codi_student_weight * student_loss + kd_loss


class SPRDTrainer(CausalLMTrainer):
    """SPRD: Schema-aware Purified Rationale Distillation Trainer.

    Implements the SPRD training contract:

    NER:
        L = ner_alpha * L_pred + ner_beta * L_evidence + ner_gamma * L_verify

    RE:
        L = re_alpha * L_pred + re_beta * L_evidence + re_gamma * L_verify
            + contrastive_lambda * L_contrastive

    Hard negatives:
        Must not enter the main prediction CE loss. If an item is marked
        is_hard_negative=True, it is routed as a verify-only example.

    Candidate-level contrastive:
        Uses different positive/negative candidate inputs:
          text + correct_candidate -> [SUPPORTED] Yes
          text + wrong_candidate   -> [SUPPORTED] No
        and optimizes max(0, margin + loss_pos - loss_neg).
    """

    LOSS_GROUP_KEYS = ("pred", "expl", "fr", "br", "vr")

    def __init__(self, contrastive_enabled=False, contrastive_lambda=0.1,
                 contrastive_margin=0.5, contrastive_temperature=1.5,
                 contrastive_sample_interval=500,
                 ddp_static_loss=True,
                 ner_alpha=0.85, ner_beta=0.10, ner_gamma=0.05,
                 re_alpha=0.60, re_beta=0.20, re_gamma=0.10,
                 schema=None, **kwargs):
        # Use RE weights as parent defaults; SPRD applies per-task weights below.
        kwargs["alpha"] = re_alpha
        kwargs["beta"] = re_beta
        kwargs["gamma"] = re_gamma
        super().__init__(**kwargs)

        self.contrastive_enabled = contrastive_enabled
        self.contrastive_lambda = contrastive_lambda
        self.contrastive_margin = contrastive_margin
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_sample_interval = contrastive_sample_interval
        self.student_snapshots = []
        self.quality_scorer = QualityScorer(schema=schema)

        self.ner_alpha = ner_alpha
        self.ner_beta = ner_beta
        self.ner_gamma = ner_gamma
        self.re_alpha = re_alpha
        self.re_beta = re_beta
        self.re_gamma = re_gamma

        self.ddp_static_loss = bool(ddp_static_loss)
        self._task_types = None

    @property
    def _tok(self):
        return self.processing_class if hasattr(self, "processing_class") else self.tokenizer

    def _get_raw_model(self):
        raw_model = self.model
        while hasattr(raw_model, "module"):
            raw_model = raw_model.module
        return raw_model

    def setup_task_types(self, train_dataset):
        """Store task_type list from dataset for diagnostics/backward compatibility."""
        if hasattr(train_dataset, "column_names") and "task_type" in train_dataset.column_names:
            self._task_types = train_dataset["task_type"]

    @staticmethod
    def _normalize_task_type(task_type: Any) -> str:
        """Map all dataset task names to a small routing vocabulary.

        Supports both legacy names ("ner", "re") and SPRD names such as
        predict_ner, explain_re, forward_ner, verify_re, candidate_contrastive.
        """
        t = str(task_type or "").strip().lower()

        if not t:
            return "re"  # conservative default for SPRD CausalLM path

        if "verify" in t and "ner" in t:
            return "verify_ner"
        if "verify" in t and ("re" in t or "relation" in t):
            return "verify_re"

        if "candidate" in t or "contrastive" in t:
            return "contrastive"

        if t.endswith("_ner") or t.startswith("ner") or t == "ner" or "_ner_" in t:
            return "ner"
        if t.endswith("_re") or t.startswith("re") or t == "re" or "relation" in t:
            return "re"

        # Raw augmentation samples usually use task_type="ner"/"re"; unknown IE
        # samples are routed to RE because RE is the stricter SPRD path.
        return "re"

    @staticmethod
    def _primary_task(task_type: Any) -> str:
        normalized = SPRDTrainer._normalize_task_type(task_type)
        if normalized.endswith("ner") or normalized == "ner":
            return "ner"
        return "re"

    @staticmethod
    def _split_batch_by_task(task_types, hard_negative_flags=None):
        """Return indices for NER, RE, verify_NER, verify_RE and contrastive-only.

        Hard negatives are routed to verify-only so their target labels cannot
        contribute to main prediction loss even if a preprocessing bug left
        prediction labels unmasked.
        """
        ner_indices, re_indices = [], []
        verify_ner_indices, verify_re_indices = [], []
        contrastive_indices = []

        hard_negative_flags = hard_negative_flags or [False] * len(task_types)

        for i, raw_t in enumerate(task_types):
            norm_t = SPRDTrainer._normalize_task_type(raw_t)
            is_hard_negative = bool(hard_negative_flags[i]) if i < len(hard_negative_flags) else False

            if norm_t == "contrastive":
                contrastive_indices.append(i)
                continue

            if is_hard_negative:
                if SPRDTrainer._primary_task(raw_t) == "ner":
                    verify_ner_indices.append(i)
                else:
                    verify_re_indices.append(i)
                continue

            if norm_t == "verify_ner":
                verify_ner_indices.append(i)
            elif norm_t == "verify_re":
                verify_re_indices.append(i)
            elif norm_t == "ner":
                ner_indices.append(i)
            elif norm_t == "re":
                re_indices.append(i)
            else:
                re_indices.append(i)

        return ner_indices, re_indices, verify_ner_indices, verify_re_indices, contrastive_indices

    @staticmethod
    def _slice_inputs(inputs, indices):
        """Slice a model-input dict by batch indices.

        Only slices tensors/lists whose first dimension matches the original
        batch. This protects non-aligned auxiliary objects from accidental
        indexing.
        """
        if not indices:
            return {}

        result = {}
        max_idx = max(indices)
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                if value.dim() > 0 and value.size(0) > max_idx:
                    result[key] = value[indices]
                else:
                    result[key] = value
            elif isinstance(value, (list, tuple)):
                if len(value) > max_idx:
                    result[key] = [value[i] for i in indices]
                else:
                    result[key] = value
            else:
                result[key] = value
        return result

    def _sub_inputs_for_indices(self, inputs, indices):
        """Build a subgroup batch containing only loss-relevant groups."""
        sub_inputs = {}
        for key in self.LOSS_GROUP_KEYS:
            if key in inputs and isinstance(inputs[key], dict):
                sub_inputs[key] = self._slice_inputs(inputs[key], indices)
        return sub_inputs


    @staticmethod
    def _active_label_mask(batch):
        labels = batch.get("labels") if isinstance(batch, dict) else None
        if labels is None:
            return None
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        return (labels != -100).any(dim=1)

    def _branch_weights(self, task_types, hard_negative_flags, branch: str, device):
        """Per-sample loss weights for DDP-safe full-batch loss."""
        if not task_types:
            return None

        weights = []
        hard_negative_flags = hard_negative_flags or [False] * len(task_types)

        for i, raw_t in enumerate(task_types):
            norm = self._normalize_task_type(raw_t)
            hard = bool(hard_negative_flags[i]) if i < len(hard_negative_flags) else False

            if hard:
                norm = "verify_ner" if self._primary_task(raw_t) == "ner" else "verify_re"

            if branch == "pred":
                if norm == "ner":
                    weights.append(self.ner_alpha)
                elif norm == "re":
                    weights.append(self.re_alpha)
                else:
                    weights.append(0.0)
            elif branch in {"expl", "fr", "br"}:
                if norm == "ner":
                    weights.append(self.ner_beta)
                elif norm == "re":
                    weights.append(self.re_beta)
                else:
                    weights.append(0.0)
            elif branch == "vr":
                primary = self._primary_task(raw_t)
                if primary == "ner":
                    weights.append(self.ner_gamma)
                else:
                    weights.append(self.re_gamma)
            else:
                weights.append(0.0)

        return torch.tensor(weights, dtype=torch.float32, device=device)

    def _weighted_lm_loss_full_batch(self, model, batch, sample_weights=None):
        """DDP-safe CausalLM loss.

        Always executes a forward pass when the branch exists, even if all labels
        are masked on the local rank. This avoids rank-dependent forward counts.
        """
        if batch is None or not isinstance(batch, dict) or "input_ids" not in batch:
            return None, None

        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels")
        if labels is None:
            return None, None

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        vocab_size = shift_logits.size(-1)

        token_loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.size())

        token_mask = (shift_labels != -100).float()
        active = token_mask.sum(dim=1) > 0
        denom = token_mask.sum(dim=1).clamp_min(1.0)
        sample_loss = (token_loss * token_mask).sum(dim=1) / denom
        sample_loss = torch.where(active, sample_loss, torch.zeros_like(sample_loss))

        if sample_weights is None:
            sample_weights = torch.ones_like(sample_loss, dtype=torch.float32)
        else:
            sample_weights = sample_weights.to(sample_loss.device).float()
            sample_weights = sample_weights[: sample_loss.numel()]

        weights = sample_weights * active.float()
        weight_sum = weights.sum()
        if weight_sum.item() > 0:
            loss = (sample_loss * weights).sum() / weight_sum
        else:
            # Keep graph connected while contributing exactly zero.
            loss = logits.sum() * 0.0

        return loss, outputs

    def _loss_combined_ddp_static(self, model, inputs, return_outputs=False):
        """DDP-stable SPRD loss.

        It avoids task-subgroup slicing and rank-dependent forward counts. Every
        rank runs the same existing branches: pred/expl/fr/br/vr. Per-sample
        weights decide which examples contribute to each branch.
        """
        task_types = inputs.get("task_type")
        hard_negative_flags = inputs.get("is_hard_negative")

        loss = None
        outputs_for_return = {}
        component_log = {}
        device = next(model.parameters()).device

        branch_map = [
            ("pred", "pred", self.ner_alpha > 0 or self.re_alpha > 0),
            ("expl", "expl", (not self.disable_expl_loss) and (self.ner_beta > 0 or self.re_beta > 0)),
            ("fr", "fr", self.ner_beta > 0 or self.re_beta > 0),
            ("br", "br", self.ner_beta > 0 or self.re_beta > 0),
            ("vr", "vr", self.ner_gamma > 0 or self.re_gamma > 0),
        ]

        for branch_name, input_key, enabled in branch_map:
            if not enabled or input_key not in inputs:
                continue

            active_mask = self._active_label_mask(inputs[input_key])
            if active_mask is not None:
                component_log[f"n_{branch_name}_active_local"] = int(active_mask.sum().item())
            weights = self._branch_weights(task_types, hard_negative_flags, branch_name, device)
            branch_loss, branch_outputs = self._weighted_lm_loss_full_batch(
                model, inputs[input_key], sample_weights=weights
            )
            if branch_loss is None:
                continue

            component_log[f"loss_{branch_name}_raw"] = branch_loss
            loss = branch_loss if loss is None else loss + branch_loss

            if branch_name == "pred" and branch_outputs is not None:
                outputs_for_return["pred"] = branch_outputs

        if loss is None:
            # Very defensive fallback; should not happen because pred exists.
            p = next(model.parameters())
            loss = p.sum() * 0.0

        component_log["loss_sprd_base"] = loss
        self._record_loss_log(**component_log)

        if return_outputs:
            return loss, outputs_for_return
        return loss

    def _loss_with_weights(self, model, inputs, alpha, beta, gamma, return_outputs=False):
        loss = None
        pred_outputs = None

        # Always run pred forward pass to maintain DDP sync across ranks.
        if self._has_valid_labels(inputs.get("pred")):
            pred_outputs = model(**inputs["pred"])
            pred_loss = self._reduce_loss(pred_outputs.loss)
            loss = alpha * pred_loss if alpha > 0 else 0.0 * pred_loss

        if self._has_valid_labels(inputs.get("expl")) and not self.disable_expl_loss:
            expl_outputs = model(**inputs["expl"])
            expl_loss = self._reduce_loss(expl_outputs.loss)
            weighted = beta * expl_loss if beta > 0 else 0.0 * expl_loss
            loss = weighted if loss is None else loss + weighted
            del expl_outputs

        reasoning_loss = None
        reasoning_count = 0

        if self._has_valid_labels(inputs.get("fr")):
            fr_outputs = model(**inputs["fr"])
            reasoning_loss = self._reduce_loss(fr_outputs.loss)
            reasoning_count += 1
            del fr_outputs

        if self._has_valid_labels(inputs.get("br")):
            br_outputs = model(**inputs["br"])
            br_loss = self._reduce_loss(br_outputs.loss)
            reasoning_loss = br_loss if reasoning_loss is None else reasoning_loss + br_loss
            reasoning_count += 1
            del br_outputs

        if reasoning_count > 0:
            reasoning_weight = gamma if gamma > 0 else 0.0
            reasoning_term = reasoning_weight * reasoning_loss / reasoning_count
            loss = reasoning_term if loss is None else loss + reasoning_term

        if self._has_valid_labels(inputs.get("vr")):
            vr_outputs = model(**inputs["vr"])
            vr_loss = self._reduce_loss(vr_outputs.loss)
            weighted = gamma * vr_loss if gamma > 0 else 0.0 * vr_loss
            loss = weighted if loss is None else loss + weighted
            del vr_outputs

        if loss is None:
            loss = torch.tensor(0.0, device=next(model.parameters()).device, requires_grad=True)

        if return_outputs:
            return loss, {"pred": pred_outputs} if pred_outputs is not None else {}

        if pred_outputs is not None:
            del pred_outputs

        return loss

    def _loss_combined(self, model, inputs, return_outputs=False):
        if self.ddp_static_loss or (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            loss_or_tuple = self._loss_combined_ddp_static(model, inputs, return_outputs=return_outputs)
            return loss_or_tuple

        task_types = inputs.get("task_type")
        hard_negative_flags = inputs.get("is_hard_negative")

        if not task_types:
            return self._loss_with_weights(
                model, inputs, self.re_alpha, self.re_beta, self.re_gamma, return_outputs
            )

        ner_idx, re_idx, verify_ner_idx, verify_re_idx, _ = self._split_batch_by_task(
            task_types, hard_negative_flags
        )

        groups = [
            (ner_idx, self.ner_alpha, self.ner_beta, self.ner_gamma),
            (re_idx, self.re_alpha, self.re_beta, self.re_gamma),
            (verify_ner_idx, 0.0, 0.0, self.ner_gamma),
            (verify_re_idx, 0.0, 0.0, self.re_gamma),
        ]

        total = sum(len(indices) for indices, _, _, _ in groups)

        # Always use first sample as fallback for empty groups to keep DDP sync.
        fallback_indices = [0]
        for indices, _, _, _ in groups:
            if indices:
                fallback_indices = indices
                break

        loss = None
        pred_out = None
        component_log = {
            "batch_n_ner": len(ner_idx),
            "batch_n_re": len(re_idx),
            "batch_n_verify_ner": len(verify_ner_idx),
            "batch_n_verify_re": len(verify_re_idx),
        }

        group_names = ["ner", "re", "verify_ner", "verify_re"]

        for group_name, (indices, alpha, beta, gamma) in zip(group_names, groups):
            if not indices:
                sub_inputs = self._sub_inputs_for_indices(inputs, fallback_indices)
                sub_loss, sub_out = self._loss_with_weights(
                    model, sub_inputs, 0.0, 0.0, 0.0, return_outputs=True
                )
            else:
                sub_inputs = self._sub_inputs_for_indices(inputs, indices)
                sub_loss, sub_out = self._loss_with_weights(
                    model, sub_inputs, alpha, beta, gamma, return_outputs=True
                )

                component_log[f"loss_{group_name}_weighted"] = sub_loss
                if total > 0:
                    weighted = sub_loss * (len(indices) / total)
                    loss = weighted if loss is None else loss + weighted

            if pred_out is None and sub_out and sub_out.get("pred") is not None:
                pred_out = sub_out["pred"]

            del sub_loss, sub_out

        if loss is None:
            loss = torch.tensor(0.0, device=next(model.parameters()).device, requires_grad=True)

        component_log["loss_sprd_base"] = loss
        self._record_loss_log(**component_log)

        if return_outputs:
            return loss, {"pred": pred_out} if pred_out is not None else {}
        return loss

    def _save_snapshot(self):
        raw_model = self._get_raw_model()
        adapter_state = {
            k: v.detach().cpu().clone()
            for k, v in raw_model.named_parameters()
            if v.requires_grad
        }
        self.student_snapshots.append(adapter_state)
        if len(self.student_snapshots) > 2:
            self.student_snapshots.pop(0)

    def _generate_negative(self, input_ids, attention_mask):
        if not self.student_snapshots:
            return None

        snapshot_state = self.student_snapshots[0]
        raw_model = self._get_raw_model()
        current_state = {
            k: v.data.clone()
            for k, v in raw_model.named_parameters()
            if v.requires_grad
        }

        try:
            with torch.no_grad():
                for k, v in raw_model.named_parameters():
                    if v.requires_grad and k in snapshot_state:
                        v.data.copy_(snapshot_state[k].to(v.device))

            with torch.no_grad():
                generated = _unwrap_generation_model(self.model).generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    temperature=self.contrastive_temperature,
                    do_sample=True,
                    max_new_tokens=256,
                    pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
                )
        except Exception as exc:
            logger.debug(f"SPRD self-adversarial generation failed: {exc}")
            generated = None
        finally:
            with torch.no_grad():
                for k, v in raw_model.named_parameters():
                    if v.requires_grad and k in current_state:
                        v.data.copy_(current_state[k])

        return generated

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        self._last_loss_log = {}
        if not self.contrastive_enabled:
            return self._loss_combined(model, inputs, return_outputs)

        if (
            self.state.global_step > 0
            and self.contrastive_sample_interval > 0
            and self.state.global_step % self.contrastive_sample_interval == 0
        ):
            self._save_snapshot()

        loss = self._loss_combined(model, inputs, return_outputs=False)

        task_types = inputs.get("task_type") or []
        primary_tasks = [self._primary_task(t) for t in task_types]
        has_re = (not primary_tasks) or any(t == "re" for t in primary_tasks)

        contrastive_log = {}

        # Rationale-level self-adversarial contrastive learning.
        if self.student_snapshots and has_re and "cl_pos" in inputs:
            cl_loss = self._compute_contrastive_loss(model, inputs)
            contrastive_log["loss_contrastive_self"] = cl_loss
            loss = loss + self.contrastive_lambda * cl_loss

        # Candidate-level contrastive learning from augmentation.
        if has_re and "cl_cand_pos" in inputs and "cl_cand_neg" in inputs:
            cl_cand_loss = self._compute_candidate_contrastive_loss(model, inputs)
            contrastive_log["loss_contrastive_candidate"] = cl_cand_loss
            loss = loss + self.contrastive_lambda * cl_cand_loss

        contrastive_log["loss_sprd_total"] = loss
        self._record_loss_log(**contrastive_log)

        if return_outputs:
            return loss, {}
        return loss

    def _compute_contrastive_loss(self, model, inputs):
        """Rationale-level contrastive loss with self-adversarial negatives."""
        pos_inputs = inputs["cl_pos"]
        if not self._has_valid_labels(pos_inputs):
            return torch.tensor(0.0, device=next(model.parameters()).device, requires_grad=True)

        pos_outputs = model(**pos_inputs)
        pos_loss = self._reduce_loss(pos_outputs.loss)
        del pos_outputs

        neg_input_ids = inputs.get("cl_neg_input_ids")
        neg_attention_mask = inputs.get("cl_neg_attention_mask")
        neg_labels = inputs.get("cl_neg_labels")

        if neg_input_ids is None or neg_attention_mask is None or neg_labels is None:
            return pos_loss

        neg_generated = self._generate_negative(neg_input_ids, neg_attention_mask)

        if neg_generated is not None:
            input_len = neg_input_ids.shape[1]
            neg_cl_labels = neg_generated.clone()
            neg_cl_labels[:, :input_len] = -100

            neg_outputs = model(
                input_ids=neg_generated,
                attention_mask=torch.ones_like(neg_generated),
                labels=neg_cl_labels,
            )
            neg_loss = self._reduce_loss(neg_outputs.loss)
            del neg_outputs
        else:
            neg_loss = pos_loss.new_zeros(())

        quality_scores = None
        try:
            if neg_generated is not None:
                neg_text = self._tok.decode(
                    neg_generated[0][input_len:], skip_special_tokens=True
                )
                q_score = self.quality_scorer.score(neg_text)
                quality_scores = torch.tensor([q_score], device=pos_loss.device)
        except Exception:
            pass

        return compute_contrastive_loss(
            pos_loss,
            neg_loss.unsqueeze(0),
            quality_scores=quality_scores,
            margin=self.contrastive_margin,
        )

    def _per_sample_lm_loss(self, model, batch):
        """Token CE loss per sample for CausalLM batches.

        This function is DDP-safe: it always executes a forward pass for an
        existing candidate branch. Inactive dummy examples return zero loss.
        """
        labels = batch.get("labels")
        if labels is None:
            device = next(model.parameters()).device
            return torch.zeros(0, device=device)

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            use_cache=False,
        )
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        vocab_size = shift_logits.size(-1)
        token_loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.size())

        token_mask = (shift_labels != -100).float()
        denom = token_mask.sum(dim=1).clamp_min(1.0)
        per_sample = (token_loss * token_mask).sum(dim=1) / denom

        active = token_mask.sum(dim=1) > 0
        per_sample = torch.where(active, per_sample, per_sample * 0.0)
        return per_sample

    def _compute_candidate_contrastive_loss(self, model, inputs):
        """Candidate-level pairwise ranking loss.

        L = mean(max(0, margin + loss_pos - loss_neg))

        Higher-quality pairs from augmentation can be up-weighted with
        cl_cand_quality. The value is treated as a confidence weight, not as a
        label; it is clipped to [0, 1].
        """
        pos_inputs = inputs["cl_cand_pos"]
        neg_inputs = inputs["cl_cand_neg"]

        pos_losses = self._per_sample_lm_loss(model, pos_inputs)
        neg_losses = self._per_sample_lm_loss(model, neg_inputs)

        n = min(pos_losses.numel(), neg_losses.numel())
        if n == 0:
            return torch.tensor(0.0, device=next(model.parameters()).device, requires_grad=True)

        pos_losses = pos_losses[:n]
        neg_losses = neg_losses[:n]

        pair_losses = torch.clamp(pos_losses - neg_losses + self.contrastive_margin, min=0.0)

        quality = inputs.get("cl_cand_quality")
        if isinstance(quality, torch.Tensor) and quality.numel() > 0:
            quality = quality.to(pair_losses.device).float().view(-1)[:n].clamp(0.0, 1.0)
            if quality.numel() == n:
                active = quality > 0
                if active.any():
                    pair_losses = pair_losses[active]
                    quality = quality[active]
                    return (pair_losses * quality).sum() / quality.sum().clamp_min(1e-8)
                return pair_losses.sum() * 0.0

        return pair_losses.mean()


class UIETrainer(LossLoggingMixin, Seq2SeqTrainer):
    """Custom trainer supporting step_by_step, revthink, and combined modes."""

    def __init__(self, mode: str = "step_by_step", alpha: float = 0.5, beta: float = 0.2,
                 gamma: float = 0.3, verify_weight: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.verify_weight = verify_weight

    def _get_prediction_batch(self, inputs):
        if not isinstance(inputs, dict):
            return inputs
        if self.mode in ("step_by_step", "combined") and "pred" in inputs:
            return inputs["pred"]
        if self.mode == "revthink":
            for key in ("pred", "fr", "br", "bq"):
                if key in inputs:
                    return inputs[key]
        return inputs

    @staticmethod
    def _reduce_loss(loss):
        if hasattr(loss, "dim") and loss.dim() > 0:
            return loss.mean()
        return loss

    @staticmethod
    def _has_valid_labels(batch):
        if batch is None or not isinstance(batch, dict):
            return False
        labels = batch.get("labels")
        if labels is None:
            return False
        # Handle both 2D and 3D tensors
        if labels.dim() == 3:
            # Shape: [batch_size, num_groups, seq_len]
            return (labels != -100).any().item()
        return (labels != -100).any().item()

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
        prediction_inputs = self._get_prediction_batch(inputs)
        if not isinstance(prediction_inputs, dict):
            return super().prediction_step(model, prediction_inputs, prediction_loss_only, ignore_keys=ignore_keys)

        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(model, prediction_inputs, prediction_loss_only, ignore_keys=ignore_keys)

        has_labels = "labels" in prediction_inputs
        generation_inputs = self._prepare_inputs(dict(prediction_inputs))

        generation_kwargs = {
            "max_length": self.args.generation_max_length or getattr(model.config, "max_length", None),
            "num_beams": self.args.generation_num_beams or getattr(model.config, "num_beams", None),
        }
        generation_kwargs.update({k: v for k, v in gen_kwargs.items() if v is not None})
        generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}

        with torch.no_grad():
            generated_tokens = _unwrap_generation_model(model).generate(
                input_ids=generation_inputs["input_ids"],
                attention_mask=generation_inputs.get("attention_mask"),
                **generation_kwargs,
            )
            loss = None
            if has_labels:
                loss = self.compute_loss(model, inputs).detach()
                if loss.dim() > 0:
                    loss = loss.mean()

        if generation_kwargs.get("max_length") is not None and generated_tokens.shape[-1] < generation_kwargs["max_length"]:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, generation_kwargs["max_length"])

        labels = None
        if has_labels:
            labels = generation_inputs["labels"]
            if generation_kwargs.get("max_length") is not None and labels.shape[-1] < generation_kwargs["max_length"]:
                labels = self._pad_tensors_to_max_len(labels, generation_kwargs["max_length"])

        return loss, generated_tokens, labels

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.mode == "step_by_step":
            return self._loss_step_by_step(model, inputs, return_outputs)
        elif self.mode == "revthink":
            return self._loss_revthink(model, inputs, return_outputs)
        elif self.mode == "combined":
            return self._loss_combined(model, inputs, return_outputs)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _loss_step_by_step(self, model, inputs, return_outputs):
        pred_outputs = model(**inputs["pred"])
        expl_outputs = model(**inputs["expl"])
        pred_loss = self._reduce_loss(pred_outputs.loss)
        expl_loss = self._reduce_loss(expl_outputs.loss)
        loss = self.alpha * pred_loss + (1 - self.alpha) * expl_loss
        if return_outputs:
            return loss, {"pred": pred_outputs, "expl": expl_outputs}
        return loss

    def _loss_revthink(self, model, inputs, return_outputs):
        fr_outputs = model(**inputs["fr"])
        total_loss = self._reduce_loss(fr_outputs.loss)
        count = 1
        if "bq" in inputs:
            bq_outputs = model(**inputs["bq"])
            total_loss += self._reduce_loss(bq_outputs.loss)
            count += 1
        if "br" in inputs:
            br_outputs = model(**inputs["br"])
            total_loss += self._reduce_loss(br_outputs.loss)
            count += 1
        loss = total_loss / count
        if return_outputs:
            return loss, {"fr": fr_outputs}
        return loss

    def _loss_combined(self, model, inputs, return_outputs):
        loss = None
        pred_outputs = None
        loss_log = {}

        if self.alpha > 0 and self._has_valid_labels(inputs.get("pred")):
            pred_outputs = model(**inputs["pred"])
            pred_loss = self._reduce_loss(pred_outputs.loss)
            loss_log["loss_pred_raw"] = pred_loss
            loss = self.alpha * pred_loss

        if self.beta > 0 and not self.disable_expl_loss and self._has_valid_labels(inputs.get("expl")):
            expl_outputs = model(**inputs["expl"])
            expl_raw = self._reduce_loss(expl_outputs.loss)
            loss_log["loss_expl_raw"] = expl_raw
            expl_loss = self.beta * expl_raw
            loss = expl_loss if loss is None else loss + expl_loss
            del expl_outputs

        reasoning_loss = None
        reasoning_count = 0
        if self._has_valid_labels(inputs.get("fr")):
            fr_outputs = model(**inputs["fr"])
            reasoning_loss = self._reduce_loss(fr_outputs.loss)
            loss_log["loss_fr_raw"] = reasoning_loss
            reasoning_count += 1
            del fr_outputs
        if self._has_valid_labels(inputs.get("br")):
            br_outputs = model(**inputs["br"])
            br_loss = self._reduce_loss(br_outputs.loss)
            loss_log["loss_br_raw"] = br_loss
            reasoning_loss = br_loss if reasoning_loss is None else reasoning_loss + br_loss
            reasoning_count += 1
            del br_outputs

        if reasoning_count > 0 and self.gamma > 0:
            reasoning_term = self.gamma * reasoning_loss / reasoning_count
            loss = reasoning_term if loss is None else loss + reasoning_term

        # Verify loss (Module B): verify_input → verify_target
        if self.verify_weight > 0 and self._has_valid_labels(inputs.get("vr")):
            vr_outputs = model(**inputs["vr"])
            vr_raw = self._reduce_loss(vr_outputs.loss)
            loss_log["loss_vr_raw"] = vr_raw
            vr_loss = self.verify_weight * vr_raw
            loss = vr_loss if loss is None else loss + vr_loss
            del vr_outputs

        if loss is None:
            loss = torch.tensor(0.0, device=next(model.parameters()).device, requires_grad=True)

        loss_log["loss_total_raw"] = loss
        self._record_loss_log(**loss_log)

        if return_outputs:
            return loss, {"pred": pred_outputs} if pred_outputs is not None else {}
        if pred_outputs is not None:
            del pred_outputs
        return loss
