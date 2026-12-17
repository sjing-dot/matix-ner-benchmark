"""Bounded context insertion shared by the two GLiNER families."""
import json


def prepare(x, mode, splitter, limit):
    if mode not in ("prepend", "append") or not x.previously_extracted:
        return x.message, 0
    history = json.dumps({k:v.value for k,v in x.previously_extracted.items()},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    while history:
        prefix = "Previous context: " + history + "\nCurrent message: "
        text, offset = ((prefix + x.message, len(prefix)) if mode == "prepend"
                        else (x.message + "\nPrevious context: " + history, 0))
        if len(list(splitter(text))) <= limit:
            return text, offset
        history = history[:len(history)//2]
    return x.message, 0
