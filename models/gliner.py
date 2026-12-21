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
        precision: str = "fp32",
        words_splitter=None,
    ):
        self.name = model_id
        self.revision = revision or (REVISION if model_id == MODEL_ID else None)
        self.label_strategy = label_strategy
        self.threshold = threshold
        self.flat_ner = flat_ner
        self.multi_label = multi_label
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        options = {}
        if words_splitter is not None:
            # GLiNER 0.2.30 forwards a bare splitter to the encoder as well,
            # which rejects it. Supply the complete span processor instead.
            from gliner.model import UniEncoderSpanGLiNER
            from huggingface_hub import hf_hub_download
            from transformers import AutoTokenizer

            cache = dict(revision=self.revision, local_files_only=True)
            path = hf_hub_download(model_id, "gliner_config.json", **cache)
            config = UniEncoderSpanGLiNER.config_class.from_json_file(path)
            tokenizer = AutoTokenizer.from_pretrained(model_id, **cache)
            options["data_processor"] = UniEncoderSpanGLiNER.data_processor_class(
                config, tokenizer, words_splitter
            )
        self.model = GLiNER.from_pretrained(
            model_id, revision=self.revision, map_location=device, local_files_only=True, **options
        )
        self.model.to(dtype=dtype).eval()

    @torch.inference_mode()
    def predict(self, inputs: NERInput) -> NEROutput:
        if not inputs.to_extract:
            return {}
        if self.label_strategy in ("simple", "hybrid"):
            from types import SimpleNamespace
            from schemas.labels import translate
            slots = translate(inputs, SimpleNamespace(labels=self.label_strategy, language="english", context="off"))
        else:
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
