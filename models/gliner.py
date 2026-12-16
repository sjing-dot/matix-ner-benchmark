"""Context-free GLiNER adapter using locally cached weights."""

import torch
from gliner import GLiNER

from models.base import BaseNERModel, NERInput, NEROutput
from models.label_mapping import build_labels

MODEL_ID = "urchade/gliner_multi-v2.1"
REVISION = "443d26d654e0324125a96bebd8e796c14ff2efe6"


class GLiNERModel(BaseNERModel):
    def __init__(
        self,
        model_id: str = MODEL_ID,
        *,
        revision: str | None = None,
        device: str = "cpu",
        threshold: float = 0.5,
        label_strategy: str = "readable",
        flat_ner: bool = False,
        multi_label: bool = True,
    ):
        self.name = model_id
        self.revision = revision or (REVISION if model_id == MODEL_ID else None)
        self.label_strategy = label_strategy
        self.threshold = threshold
        self.flat_ner = flat_ner
        self.multi_label = multi_label
        self.model = GLiNER.from_pretrained(
            model_id, revision=self.revision, map_location=device, local_files_only=True
        )
        self.model.float().eval()

    @torch.inference_mode()
    def predict(self, inputs: NERInput) -> NEROutput:
        if not inputs.to_extract:
            return {}
        labels = build_labels(inputs.to_extract, inputs.input_types, self.label_strategy)
        slots = {label: slot for slot, label in labels.items()}
        message = inputs.message
        entities = self.model.predict_entities(
            message, list(slots), threshold=self.threshold,
            flat_ner=self.flat_ner, multi_label=self.multi_label,
        )
        return self.format_spans(inputs, slots, entities)

    @staticmethod
    def format_spans(inputs: NERInput, slots: dict[str, str], entities) -> NEROutput:
        message = inputs.message
        # Each slot owns its offsets. Different labels may share the same span.
        spans = {slot: set() for slot in inputs.to_extract}
        for entity in entities:
            label = entity["label"]
            start, end = entity["start"], entity["end"]
            if label not in slots:
                raise ValueError(f"Unexpected GLiNER label: {label!r}")
            if not 0 <= start < end <= len(message):
                raise ValueError(f"Invalid GLiNER character offsets: {start}, {end}")
            spans[slots[label]].add((start, end))

        output: NEROutput = {}
        for slot, offsets in spans.items():
            if offsets:
                values = [message[start:end] for start, end in sorted(offsets)]
                multiple = len(values) > 1 or inputs.input_types[slot].startswith("list<")
                output[slot] = values if multiple else values[0]
        return output
