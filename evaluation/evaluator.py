"""Run independent NER turns and summarise their saved scores."""

import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from evaluation.metrics import SampleResult, aggregate_metrics, latency_metrics, score_sample
from models.base import BaseNERModel, NERInput, NEROutput, PreviousValue


@dataclass
class InferenceResult:
    prediction: NEROutput | None
    latency_ms: float
    error_type: str | None = None
    error_message: str | None = None
    invalid_raw_output: Any = None


@dataclass
class EvaluationResult:
    sample_id: tuple[str, str]
    record: dict[str, Any]
    inference: InferenceResult
    strict: SampleResult
    normalised: SampleResult


def load_dataset(path: Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
    return records


def build_input(record: dict[str, Any]) -> NERInput:
    """Copy only the four permitted fields, including nested context values."""
    return NERInput(
        message=record["message"],
        to_extract=record["to_extract"].copy(),
        input_types=record["input_types"].copy(),
        previously_extracted={
            name: PreviousValue(value=deepcopy(item["value"]), source=item["source"])
            for name, item in record["previously_extracted"].items()
        },
    )


class InvalidPrediction(ValueError):
    """The model returned a value outside the NEROutput contract."""


def validate_prediction(prediction: object) -> NEROutput:
    """Return the unchanged prediction or raise InvalidPrediction."""
    if not isinstance(prediction, dict):
        raise InvalidPrediction("Expected a dictionary")
    for key, value in prediction.items():
        if not isinstance(key, str) or not key.strip():
            raise InvalidPrediction("Expected a non-blank string slot name")
        values = value if isinstance(value, list) else [value]
        if not values or not all(isinstance(v, str) and v.strip() for v in values):
            raise InvalidPrediction("Expected a non-blank string or a non-empty list of such strings")
    return prediction


def run_inference(model: BaseNERModel, inputs: NERInput) -> InferenceResult:
    start = time.perf_counter()
    try:
        raw = model.predict(inputs)
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        return InferenceResult(None, elapsed, type(exc).__name__, str(exc))
    elapsed = (time.perf_counter() - start) * 1000

    try:
        prediction = validate_prediction(raw)
    except InvalidPrediction as exc:
        # Keep JSON-safe snapshots for debugging, never arbitrary model objects.
        try:
            json.dumps(raw, allow_nan=False)
            snapshot = deepcopy(raw)
        except (TypeError, ValueError, RecursionError):
            snapshot = None
        return InferenceResult(None, elapsed, "InvalidPrediction", str(exc), snapshot)
    # A model may reuse its output dictionary on the next call.
    return InferenceResult(deepcopy(prediction), elapsed)


def evaluate(
    model: BaseNERModel, records: Iterable[dict[str, Any]], *, dataset: str
) -> list[EvaluationResult]:
    results = []
    for record in records:
        inference = run_inference(model, build_input(record))
        args = record["expected"], inference.prediction, record["absent"]
        results.append(EvaluationResult(
            sample_id=(dataset, record["id"]),
            record=record,
            inference=inference,
            strict=score_sample(*args, dataset=dataset, mode="strict"),
            normalised=score_sample(*args, dataset=dataset, mode="normalised"),
        ))
    return results


def _summary(results: Sequence[EvaluationResult]) -> dict[str, Any]:
    failures = Counter()
    timings = []
    for result in results:
        call = result.inference
        if call.error_type is None:
            timings.append(call.latency_ms)
        else:
            failures[call.error_type] += 1
    return {
        "strict": aggregate_metrics(r.strict for r in results),
        "normalised": aggregate_metrics(r.normalised for r in results),
        "latency": latency_metrics(timings),
        "failure_count": failures.total(),
        "failure_types": dict(failures),
    }


def _slot_summary(group: list[tuple[EvaluationResult, str]]) -> dict[str, Any]:
    """Pool one slot per observation and omit all whole-sample statistics."""
    summary: dict[str, Any] = {"slot_count": len(group)}
    for mode in ("strict", "normalised"):
        observations = []
        for result, name in group:
            sample = getattr(result, mode)
            observations.append(replace(sample, slots={name: sample.slots[name]}))
        metrics = aggregate_metrics(observations)
        summary[mode] = {
            key: value for key, value in metrics.items()
            if key in {"tp", "fp", "fn", "incorrect_value_rate"}
            or key.startswith("micro_") or ("slot" in key and "sample" not in key and "macro" not in key)
        }
    return summary


def build_report(results: Sequence[EvaluationResult]) -> dict[str, Any]:
    """Build JSON-compatible summaries without calling the model again."""
    samples = {key: defaultdict(list) for key in (
        "dataset", "language", "difficulty", "conversation", "kind", "agent", "task"
    )}
    slots = {"input_type": defaultdict(list), "slot_name": defaultdict(list)}
    for result in results:
        dataset, _ = result.sample_id
        record = result.record
        samples["dataset"][dataset].append(result)
        for key in ("language", "kind", "agent"):
            samples[key][record[key]].append(result)
        samples["difficulty"]["hard" if record["hard"] else "normal"].append(result)
        samples["conversation"]["chained" if "chain" in record else "standalone"].append(result)
        samples["task"][f"{dataset}/{record['file']}"].append(result)

        for name in result.strict.slots:
            input_type = record["input_types"].get(name, "unrequested")
            slots["input_type"][input_type].append((result, name))
            slots["slot_name"][name].append((result, name))

    breakdowns = {
        key: {label: _summary(group) for label, group in groups.items()}
        for key, groups in samples.items()
    }
    for key, groups in slots.items():
        breakdowns[key] = {label: _slot_summary(group) for label, group in groups.items()}
    return {"overall": _summary(results), "breakdowns": breakdowns}
