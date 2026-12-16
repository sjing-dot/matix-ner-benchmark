"""English extraction labels derived solely from the requested schema."""

_READABLE = {
    "action": "scheduled action",
    "cc": "copied email recipient",
    "change": "revision instruction",
    "content": "email body",
    "count": "requested count",
    "date_to": "end date",
    "due": "due date",
    "each_meeting": "meeting scope",
    "event": "meeting or event name",
    "event_date": "existing event date",
    "event_time": "existing event time",
    "field": "profile field",
    "file_ref": "file reference",
    "focus": "calendar availability",
    "job_action": "scheduled job action",
    "kind": "reminder category",
    "location": "meeting location",
    "minutes_before": "advance notice duration",
    "note": "accompanying note",
    "notes": "task notes",
    "people": "participants or recipients",
    "person_role": "person relationship",
    "scope": "message scope",
    "send_at": "sending date and time",
    "shift": "time adjustment",
    "state": "reminder state",
    "subject": "email subject",
    "team": "team members",
    "text": "profile update statement",
    "thread": "email thread",
    "until": "end date",
    "value": "profile value",
    "within_days": "search period in days",
    "brand": "user's business brand",
    "brands": "compared brands",
    "criteria": "selection criteria change",
    "figures": "monetary amount",
    "place": "individual site location",
    "places": "compared site locations",
    "radius": "search radius",
    "top_n": "requested result count",
}


def build_labels(to_extract: list[str], input_types: dict[str, str], strategy: str) -> dict[str, str]:
    """Return an ordered, invertible slot-to-label map."""
    if strategy not in {"raw", "readable"}:
        raise ValueError(f"Unknown label strategy: {strategy}")
    labels = {}
    for slot in to_extract:
        label = slot
        if strategy == "readable":
            label = _READABLE.get(slot, slot.replace("_", " "))
            if slot == "query":
                label = {"text": "search phrase", "title": "task search title"}.get(input_types[slot], label)
            if slot in {"date", "time"} and f"event_{slot}" in to_extract:
                label = f"proposed new event {slot}"
        if label in labels.values():
            raise ValueError(f"Duplicate entity label {label!r} for slot {slot!r}")
        labels[slot] = label
    return labels
