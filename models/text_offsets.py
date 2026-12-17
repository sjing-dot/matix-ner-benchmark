"""Optional Unicode cleanup with half-open source coordinates."""
import unicodedata

MARKS = ((0x610,0x61A),(0x64B,0x65F),(0x670,0x670),(0x6D6,0x6ED))
FORMAT = ((0x200B,0x200F),(0x202A,0x202E),(0x2066,0x2069),(0xFEFF,0xFEFF))
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def preprocess(text, mode):
    """Return processed text and original intervals for each retained character."""
    if mode not in {"digits","card","card_digits"}:
        raise ValueError(f"Unknown preprocessing {mode}")
    output, intervals = [], []
    i = 0
    while i < len(text):
        end = i + 1
        if mode != "digits":
            while end < len(text) and unicodedata.combining(text[end]):
                end += 1
        chunk = unicodedata.normalize("NFC",text[i:end]) if mode != "digits" else text[i:end]
        for c in chunk:
            if mode != "digits" and (c == "ـ" or any(a <= ord(c) <= b for a,b in MARKS+FORMAT)):
                continue
            output.append(c.translate(DIGITS) if mode.endswith("digits") else c)
            intervals.append((i,end))
        i = end
    return "".join(output), intervals


def source_span(intervals,start,end):
    if ((start and intervals[start-1] == intervals[start]) or
            (end < len(intervals) and intervals[end-1] == intervals[end])):
        raise ValueError("Ambiguous boundary within a normalised sequence")
    return intervals[start][0],intervals[end-1][1]
