"""Local single-span SQuAD2 baseline. No state or annotation inputs."""
import json
from math import isfinite
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from models.base import BaseNERModel, NERInput, NEROutput

MODEL_ID = "timpal0l/mdeberta-v3-base-squad2"
REVISION = "08d6e89c7a6557f967db2e1021f7f640483400ed"
CHECKPOINT = Path(__file__).parent / "cache" / MODEL_ID / REVISION
MAPPING = Path(__file__).with_name("questions_v1.json")
QUESTIONS = json.loads(MAPPING.read_text())


def question(slot: str, requested: list[str]) -> str:
    entry = QUESTIONS[slot]
    if isinstance(entry, str):
        return entry
    return next((entry[key] for key in requested if key in entry), entry["default"])


def decode(message, offsets, context, cls, starts, ends):
    """Maximise the endpoint sum over all ordered, nonblank context spans."""
    if not all(map(isfinite, starts + ends)):
        raise ValueError("Non-finite QA logits")
    valid = [i for i in context if 0 <= offsets[i][0] < offsets[i][1] <= len(message)]
    best = None
    for j in valid:
        end = offsets[j][1]
        for i in valid:
            if i > j:
                break
            start = offsets[i][0]
            score = starts[i] + ends[j]
            if best is not None and score <= best[0]:
                continue
            if start < end and message[start:end].strip():
                best = score, i, j
    if best is None:
        raise ValueError("No valid context span for non-empty message")
    score, i, j = best
    start, end = offsets[i][0], offsets[j][1]
    null = starts[cls] + ends[cls]
    return dict(start=start, end=end, answer=message[start:end],
                start_logit=starts[i], end_logit=ends[j], answer_score=score,
                null_start=starts[cls], null_end=ends[cls], null_score=null,
                margin=score-null)


class ExtractiveQA(BaseNERModel):
    name = MODEL_ID

    def __init__(self, checkpoint=CHECKPOINT):
        options = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, **options)
        if not self.tokenizer.is_fast or self.tokenizer.cls_token_id is None:
            raise ValueError("QA requires fast offsets and a CLS null position")
        self.model, info = AutoModelForQuestionAnswering.from_pretrained(
            checkpoint, use_safetensors=True, dtype=torch.float32,
            output_loading_info=True, **options)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"Incomplete QA checkpoint: {info}")
        self.model.cpu().eval()
        self.limit = self.model.config.max_position_embeddings
        if self.model.config.model_type == "xlm-roberta":
            # Non-padding positions start at padding_idx + 1.
            self.limit = min(self.tokenizer.model_max_length,
                             self.limit - self.model.config.pad_token_id - 1)
        self.forward_calls = 0

    def questions(self, inputs):
        if getattr(self,"prompts",None) is not None:
            return [self.prompts[slot] for slot in inputs.to_extract]
        return [question(slot, inputs.to_extract) for slot in inputs.to_extract]

    def encode(self, questions, message):
        batch = self.tokenizer(questions, [message]*len(questions), padding=True,
                               truncation=False, return_offsets_mapping=True,
                               return_special_tokens_mask=True, return_tensors="pt")
        if batch.input_ids.size(1) > self.limit:
            raise ValueError(f"Question and context exceed {self.limit} tokens")
        return batch

    @torch.inference_mode()
    def predict(self, inputs: NERInput) -> NEROutput:
        self.trace = {}
        slots, message = inputs.to_extract, inputs.message
        if not slots or not message.strip():
            return {}
        questions = self.questions(inputs)
        batch = self.encode(questions, message)
        offsets = batch.pop("offset_mapping").tolist()
        special = batch.pop("special_tokens_mask").tolist()
        self.forward_calls += 1
        output = self.model(**batch)
        if not (output.start_logits.shape == output.end_logits.shape == batch.input_ids.shape):
            raise ValueError("Unexpected QA logits shape")
        result = {}
        for index, slot in enumerate(slots):
            ids = batch.input_ids[index].tolist()
            mask = batch.attention_mask[index].tolist()
            flags = special[index]
            cls, = [i for i, token in enumerate(ids)
                    if token == self.tokenizer.cls_token_id and flags[i] and mask[i]]
            context = [i for i, seq in enumerate(batch.sequence_ids(index))
                       if seq == 1 and mask[i] and not flags[i]]
            span = decode(message, offsets[index], context, cls,
                          output.start_logits[index].tolist(), output.end_logits[index].tolist())
            if span["margin"] > 0:
                value = span["answer"]
                result[slot] = [value] if inputs.input_types[slot].startswith("list<") else value
            self.trace[slot] = dict(question=questions[index], tokens=sum(mask),
                                    prediction=result.get(slot), **span)
        return result
