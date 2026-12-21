"""Local GLiNER2 adapter with offset-grounded entity and record outputs."""
from dataclasses import dataclass, replace
from math import isfinite

import torch

from schemas.labels import translate
from models.context import prepare
from models.text_offsets import preprocess, source_span
from models.base import BaseNERModel, NERInput, NEROutput

MODEL_ID = "fastino/gliner2.5-multi-v1"
REVISION = "7b005274e82da37dcf1f5fd9d6a2ef413c6a004c"


@dataclass(frozen=True)
class Settings:
    extraction_mode: str = "entity"
    labels: str = "simple"
    threshold: float = .5
    overlap_policy: str = "flat"
    context: str = "off"
    language: str = "english"
    preprocessing: str = "raw"

    def name(self):
        return (f"{self.extraction_mode}_{self.labels}_{self.language}_{self.context}_"
                f"{self.overlap_policy}_{self.threshold:.2f}"
                + ("" if self.preprocessing=="raw" else "_"+self.preprocessing))


def schema_fields(inputs, settings):
    """Return native field name -> (benchmark key, optional description)."""
    native = settings.labels == "native"
    if native:
        settings = replace(settings, labels="descriptive")
    if settings.language == "arabic":
        settings = replace(settings, language="arabic_only")
    elif settings.language == "script":
        settings = replace(settings,language="arabic")
    if native and settings.language == "separate":
        raise ValueError("Separate labels require separate field names")
    labels = translate(inputs, settings)
    if native:
        return {slot: (slot, label) for label, slot in labels.items()}
    return {label: (slot, None) for label, slot in labels.items()}


class GLiNER2Model(BaseNERModel):
    def __init__(self, model_id=MODEL_ID, *, revision=None, device="cpu", threshold=.5,
                 label_strategy="simple", extraction_mode="entity", context_strategy="off",
                 overlap_policy="flat", precision="fp32", language="english", preprocessing="raw"):
        from gliner2 import AutoExtractor

        self.name = model_id
        self.revision = revision or (REVISION if model_id == MODEL_ID else None)
        self.settings = Settings(extraction_mode, label_strategy, threshold,
                                 overlap_policy, context_strategy, language, preprocessing)
        dtype = {"fp32":torch.float32, "fp16":torch.float16, "bf16":torch.bfloat16}[precision]
        model = AutoExtractor.from_pretrained(model_id, revision=self.revision, local_files_only=True)
        self.model = model.to(device=device, dtype=dtype).eval()
        self.trace = {}

    def extract(self, text, fields):
        s = self.settings
        options = dict(threshold=s.threshold, include_confidence=True, include_spans=True,
                       overlap_policy=s.overlap_policy)
        if s.extraction_mode == "entity":
            labels = ({name: desc for name, (_,desc) in fields.items()}
                      if s.labels == "native" else list(fields))
            return self.model.extract_entities(text, labels, **options)
        if s.extraction_mode != "structured":
            raise ValueError("Unknown extraction mode")
        schema = self.model.create_schema()
        record = schema.structure("request")
        for name, (_, desc) in fields.items():
            record.field(name, dtype="list", description=desc)
        return self.model.extract(text, schema, **options)

    @torch.inference_mode()
    def predict(self, inputs: NERInput) -> NEROutput:
        self.trace = dict(kept=[], rejected=[], ungrounded=[], duplicates=0)
        if not inputs.to_extract:
            return {}
        fields = schema_fields(inputs,self.settings)
        # The development export preserves field status, without previous values.
        prefixes = getattr(self, "history_prefixes", {})
        if self.settings.context == "aware" and prefixes:
            fields = {(prefixes[slot]+" " if slot in prefixes else "")+name: (slot,desc)
                      for name,(slot,desc) in fields.items()}
        current = inputs
        intervals = None
        if self.settings.preprocessing != "raw":
            message, intervals = preprocess(inputs.message, self.settings.preprocessing)
            current = replace(inputs,message=message)
            self.trace["source_intervals"] = intervals
        text, offset = prepare(current, self.settings.context, str.split, self.model.config.max_len)
        self.trace.update(fields=fields, offset=offset)
        raw = self.extract(text, fields)
        self.trace["native"] = raw
        if not isinstance(raw, dict):
            raise ValueError("Expected a native result object")
        key = "entities" if self.settings.extraction_mode == "entity" else "request"
        records = raw[key] if key in raw else raw
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            raise ValueError("Expected a list of native records")
        spans = {}
        for record in records:
            for label, items in record.items():
                slot = fields.get(label, (label,None))[0]
                if items is None:
                    continue
                for item in items if isinstance(items,list) else [items]:
                    if not isinstance(item,dict) or not isinstance(item.get("text"),str):
                        self.trace["ungrounded"].append(item)
                        raise ValueError("Native result lacks a text span")
                    a,b = item.get("start"),item.get("end")
                    if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text)
                            or text[a:b] != item["text"]):
                        self.trace["ungrounded"].append(item)
                        raise ValueError("Native span does not match its source")
                    if not isfinite(item["confidence"]):
                        raise ValueError("Invalid confidence")
                    start,end = a-offset,b-offset
                    if not 0 <= start < end <= len(current.message):
                        self.trace["rejected"].append(dict(slot=slot, **item))
                        continue
                    if intervals is not None:
                        start,end = source_span(intervals,start,end)
                    offsets = spans.setdefault(slot,set())
                    if (start,end) in offsets:
                        self.trace["duplicates"] += 1
                        continue
                    offsets.add((start,end))
                    self.trace["kept"].append(dict(slot=slot,start=start,end=end,
                                                   confidence=item["confidence"]))
        output = {}
        for slot,offsets in spans.items():
            values = [inputs.message[a:b] for a,b in sorted(offsets)]
            multi = len(values)>1 or inputs.input_types.get(slot,"").startswith("list<")
            output[slot] = values if multi else values[0]
        return output
