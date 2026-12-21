"""Summarize raw slot errors independently of any checkpoint."""
import re

from evaluation.metrics import score_sample, values_match


def width(text):
    return len(re.findall(r"\w+(?:[-_]\w+)*|\S", text))


def values(item):
    return [] if item is None else [item] if isinstance(item, str) else item


def errors(dataset, types, gold, predicted):
    """One row per failed slot. Hints may overlap and never change scoring."""
    result = score_sample(gold, predicted, [z for z in types if z not in gold],
                          dataset=dataset, mode="normalised")
    for name, slot in result.slots.items():
        if slot.status in {"exact", "correct_absence"}:
            continue
        target = values(gold.get(name))
        actual = values((predicted or {}).get(name))
        clues = []
        if len(target) > 1 and slot.tp and slot.fn:
            clues.append("partial_list")
        if types.get(name) in {"text", "title"}:
            clues.append("free_text")
        if any(width(v) > 5 for v in target):
            clues.append("long")
        if slot.fn and any(a != b and (a in b or b in a) for a in actual for b in target):
            clues.append("possible_boundary")
        if slot.fp and any(values_match(v, a, slot_name=z, dataset=dataset, mode="normalised")
                           for z, entry in gold.items() if z != name
                           for v in values(entry) for a in actual):
            clues.append("possible_wrong_role")
        yield dict(slot=name, type=types.get(name), status=slot.status, tp=slot.tp,
                   fp=slot.fp, fn=slot.fn, clues=clues)
