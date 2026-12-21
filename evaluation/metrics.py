"""Model-independent scoring of raw slot extractions."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil
from statistics import mean, median
from typing import Literal

from models.base import NEROutput

Mode = Literal["strict", "normalised"]
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TEMPORAL = {"date", "event_date", "date_to", "until", "due", "time", "event_time",
             "time_window", "send_at", "recurrence"}
_DURATIONS = {"duration", "shift", "minutes_before"}
_PEOPLE = {"person", "people", "manager", "team", "cc"}


@dataclass
class SlotResult:
    tp: int
    fp: int
    fn: int
    status: str


@dataclass
class SampleResult:
    slots: dict[str, SlotResult]
    exact_match: bool
    expected_empty: bool
    predicted_empty: bool
    failed: bool


def normalise_value(value: str, *, slot_name: str, dataset: str) -> str:
    """Normalise comparison text while preserving punctuation and URL paths."""
    words = unicodedata.normalize("NFC", value).split()
    for i, word in enumerate(words):
        host = re.search(r"https?://[^/?#]+", word, re.IGNORECASE)
        boundary = host.end() if host else len(word)
        words[i] = word[:boundary].translate(_DIGITS).casefold() + word[boundary:]

    location = dataset == "site" and slot_name in {"place", "places", "city"}
    # Free-text prepositions can be part of the content ("On call").
    # Allow one preposition followed by one article or location marker.
    if len(words) > 1 and (
        (slot_name in _TEMPORAL and words[0] in {"on", "at", "by", "يوم"})
        or (slot_name in _DURATIONS and words[0] == "for")
        or (location and words[0] in {"near", "in", "on", "at", "في", "عند"})
    ):
        words.pop(0)
    if len(words) > 1 and (words[0] == "the" or (location and words[0] in {"district", "حي"})):
        words.pop(0)
    if len(words) > 1:
        if location and words[-1] == "district":
            words.pop()
        elif dataset == "site" and slot_name == "business_type" and words[-1] in {"shop", "store"}:
            words.pop()
    return " ".join(words)


def _arabic_prefix_match(longer: str, shorter: str, *, bare: bool) -> bool:
    """Bare و, ب and ل can also be part of the word itself."""
    if not re.match(r"[ء-ي]", shorter):
        return False
    if longer.startswith("لل") and shorter == "ال" + longer[2:]:
        return True
    if longer in {"ال" + shorter, "وال" + shorter, "بال" + shorter, "لل" + shorter}:
        return True
    return bare and longer in {"و" + shorter, "ب" + shorter, "ل" + shorter}


def values_match(
    expected: str, predicted: str, *, slot_name: str, dataset: str, mode: Mode
) -> bool:
    if mode == "strict":
        return expected == predicted
    if mode != "normalised":
        raise ValueError(f"Unknown matching mode: {mode}")
    a = normalise_value(expected, slot_name=slot_name, dataset=dataset)
    b = normalise_value(predicted, slot_name=slot_name, dataset=dataset)
    # For names, accept an attached clitic in the prediction, but never
    # remove a bare initial from the annotated name. The reverse is ambiguous.
    bare = slot_name in _TEMPORAL | _DURATIONS | {"event"} or (
        dataset == "site" and slot_name in {"place", "places", "city", "business_type"}
    )
    return (
        a == b
        or _arabic_prefix_match(a, b, bare=bare)
        or _arabic_prefix_match(b, a, bare=bare or slot_name in _PEOPLE)
    )


def _values(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else value


def _match_count(candidates: list[list[int]]) -> int:
    """Maximum one-to-one matches between expected and predicted occurrences."""
    owner: dict[int, int] = {}

    def assign(expected: int, seen: set[int]) -> bool:
        for predicted in candidates[expected]:
            if predicted in seen:
                continue
            seen.add(predicted)
            # A previous match can move to another compatible prediction.
            if predicted not in owner or assign(owner[predicted], seen):
                owner[predicted] = expected
                return True
        return False

    return sum(assign(i, set()) for i in range(len(candidates)))


def score_slot(
    expected: str | list[str] | None,
    predicted: str | list[str] | None,
    *,
    slot_name: str,
    dataset: str,
    mode: Mode,
) -> SlotResult:
    """Score one requested slot. Here None denotes a missing key."""
    gold, actual = _values(expected), _values(predicted)
    if expected is None:
        status = "correct_absence" if predicted is None else "unexpected"
        return SlotResult(0, len(actual), 0, status)
    if predicted is None:
        return SlotResult(0, 0, len(gold), "missing")

    candidates = [
        [
            j for j, prediction in enumerate(actual)
            if values_match(value, prediction, slot_name=slot_name, dataset=dataset, mode=mode)
        ]
        for value in gold
    ]
    tp = _match_count(candidates)
    ordered = len(gold) == len(actual) and all(i in row for i, row in enumerate(candidates))
    same_shape = isinstance(expected, list) == isinstance(predicted, list)
    exact = ordered and (mode == "normalised" or same_shape)
    return SlotResult(tp, len(actual) - tp, len(gold) - tp, "exact" if exact else "incorrect")


def score_sample(
    expected: NEROutput,
    predicted: NEROutput | None,
    absent: list[str],
    *,
    dataset: str,
    mode: Mode,
) -> SampleResult:
    """Score one turn. None is a failed call and {} is a successful empty result."""
    if predicted is None:
        slots = {k: SlotResult(0, 0, len(_values(v)), "failed") for k, v in expected.items()}
        slots.update({k: SlotResult(0, 0, 0, "failed_absent") for k in absent})
        return SampleResult(
            slots, exact_match=False, expected_empty=not expected, predicted_empty=False, failed=True
        )

    slots = {
        k: score_slot(expected.get(k), predicted.get(k), slot_name=k, dataset=dataset, mode=mode)
        for k in [*expected, *absent]
    }
    for k, value in predicted.items():
        if k not in slots:
            slots[k] = SlotResult(0, len(_values(value)), 0, "unrequested")
    exact = all(s.status in {"exact", "correct_absence"} for s in slots.values())
    return SampleResult(
        slots, exact_match=exact, expected_empty=not expected, predicted_empty=not predicted, failed=False
    )


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def slot_accuracies(metrics):
    """Derive whole-field counts from current or archived evaluator counters."""
    populated = metrics["expected_slot_count"]
    correct = metrics["exact_slot_count"]
    observed = metrics["observed_absent_slot_count"]
    absent = observed + metrics["failed_absent_slot_count"]
    empty = observed - metrics["unexpected_slot_count"]
    return {
        "requested_slot_count": populated + absent,
        "correct_requested_slot_count": correct + empty,
        "incorrect_requested_slot_count": populated + absent - correct - empty,
        "populated_slot_count": populated,
        "correct_populated_slot_count": correct,
        "incorrect_populated_slot_count": populated - correct,
        "absent_slot_count": absent,
        "correct_absent_slot_count": empty,
        "incorrect_absent_slot_count": absent - empty,
        "all_slot_accuracy": _rate(correct + empty, populated + absent),
        "populated_slot_accuracy": _rate(correct, populated),
        "absent_slot_accuracy": _rate(empty, absent),
        "observed_absent_slot_accuracy": _rate(empty, observed),
    }


def aggregate_metrics(results: Iterable[SampleResult]) -> dict[str, int | float | None]:
    """Pool counts before computing rates. Unobserved rates are None."""
    tp = fp = fn = 0
    samples = failures = exact = 0
    empty = correct_empty = false_empty = nonempty_success = 0
    counts = Counter()
    macro_sum = 0.0
    zero_slots = nonempty_exact = 0
    for result in results:
        samples += 1
        failures += result.failed
        exact += result.exact_match
        if result.expected_empty:
            empty += 1
            correct_empty += result.predicted_empty
        elif not result.failed:
            nonempty_success += 1
            false_empty += result.predicted_empty
        nonempty_exact += result.exact_match and not result.expected_empty
        requested = correct = 0
        for slot in result.slots.values():
            requested += slot.status != "unrequested"
            correct += slot.status in ("exact", "correct_absence")
            tp += slot.tp
            fp += slot.fp
            fn += slot.fn
            counts[slot.status] += 1
        if requested:
            macro_sum += correct / requested
        else:
            zero_slots += 1

    populated = counts["exact"] + counts["missing"] + counts["incorrect"] + counts["failed"]
    observed_absent = counts["correct_absence"] + counts["unexpected"]
    precision = _rate(tp, tp + fp)
    if precision is None and fn:
        precision = 0.0
    metrics = {
        "sample_count": samples,
        "zero_requested_slot_sample_count": zero_slots,
        "request_macro_slot_accuracy": _rate(macro_sum, samples - zero_slots),
        "request_exact_accuracy": _rate(exact, samples),
        "nonempty_request_count": samples - empty,
        "correct_nonempty_request_count": nonempty_exact,
        "nonempty_request_exact_accuracy": _rate(nonempty_exact, samples - empty),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": precision,
        "micro_recall": _rate(tp, tp + fn),
        "micro_f1": _rate(2 * tp, 2 * tp + fp + fn),
        "expected_slot_count": populated,
        "exact_slot_count": counts["exact"],
        "missing_slot_count": counts["missing"],
        "incorrect_slot_count": counts["incorrect"],
        "failed_populated_slot_count": counts["failed"],
        "observed_absent_slot_count": observed_absent,
        "unexpected_slot_count": counts["unexpected"],
        "exact_sample_count": exact,
        "inference_failure_count": failures,
        "expected_empty_sample_count": empty,
        "correct_empty_sample_count": correct_empty,
        "false_empty_sample_count": false_empty,
        "missing_slot_rate": _rate(counts["missing"], populated),
        "incorrect_value_rate": _rate(counts["incorrect"], populated),
        "absent_slot_fpr": _rate(counts["unexpected"], observed_absent),
        "unrequested_slot_count": counts["unrequested"],
        "failed_slot_count": counts["failed"] + counts["failed_absent"],
        "failed_absent_slot_count": counts["failed_absent"],
        "sample_exact_match_accuracy": _rate(exact, samples),
        "correct_empty_prediction_rate": _rate(correct_empty, empty),
        "false_empty_prediction_rate": _rate(false_empty, nonempty_success),
        "inference_failure_rate": _rate(failures, samples),
    }
    metrics.update(slot_accuracies(metrics))
    metrics["exact_slot_accuracy"] = metrics["populated_slot_accuracy"]
    return metrics


def latency_metrics(latencies_ms: Sequence[float]) -> dict[str, float | None]:
    """Summarise successful calls in milliseconds using nearest-rank P95."""
    if not latencies_ms:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None}
    ordered = sorted(latencies_ms)
    return {
        "mean_ms": mean(ordered),
        "median_ms": median(ordered),
        "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1],
    }
