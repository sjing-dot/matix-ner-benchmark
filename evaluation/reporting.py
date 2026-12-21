"""Common export names for pooled metrics, including historical training aliases."""
from evaluation.metrics import aggregate_metrics

COLUMNS = {
    "precision": "P", "recall": "R", "f1": "F1", "strict_f1": "Strict F1",
    "all_slot_accuracy": "All", "populated_slot_accuracy": "Populated",
    "absent_slot_accuracy": "Absent", "request_exact_accuracy": "Exact",
    "nonempty_request_exact_accuracy": "Nonempty exact", "absent_slot_fpr": "FPR",
}


def summary(normalised, strict):
    m = aggregate_metrics(normalised)
    s = aggregate_metrics(strict)
    return dict(m, requests=m["sample_count"], precision=m["micro_precision"],
                recall=m["micro_recall"], f1=m["micro_f1"], strict_f1=s["micro_f1"],
                strict_tp=s["tp"], strict_fp=s["fp"], strict_fn=s["fn"],
                populated_accuracy=m["populated_slot_accuracy"], complete=m["exact_sample_count"],
                request_accuracy=m["request_exact_accuracy"], nonempty_accuracy=m["nonempty_request_exact_accuracy"],
                fpr=m["absent_slot_fpr"], false_empty_rate=m["false_empty_prediction_rate"])


def percent(value):
    return "N/A" if value is None else f"{value:.2%}"


def headline(row):
    return "  ".join(f"{label} {percent(row[key])}" for key, label in COLUMNS.items())


def markdown(rows, labels):
    names = [*labels, *COLUMNS.values()]
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    for row in rows:
        cells = [str(row[k]) for k in labels] + [percent(row[k]) for k in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
