"""Group related turns before balancing the two partitions."""
import json
import os
import random
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from evaluation.evaluator import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / os.environ.get("GLINER_STUDY", "study")


def data():
    return {(dataset, r["id"]): r for dataset in ("personal", "site")
            for r in load_dataset(ROOT / "data/slot_eval" / dataset / "all.jsonl")}


def signature(text):
    return "".join("0" if c.isdecimal() else c for c in
                   unicodedata.normalize("NFC", text).casefold() if c.isalnum())


def features(key, row):
    return ("total", key[0], row["language"], "hard" if row["hard"] else "normal",
            "empty" if not row["expected"] else "populated",
            "chain" if "chain" in row else "standalone",
            "history" if row["previously_extracted"] else "fresh")


def conversation_groups(rows):
    parent = {k: k for k in rows}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    chains, messages = {}, {}
    for k, r in sorted(rows.items()):
        if "chain" in r:
            first = chains.setdefault((k[0], r["chain"]), k)
            parent[root(k)] = root(first)
        a = signature(r["message"])
        for b, other in messages.items():
            if (a and a == b) or (min(len(a), len(b)) >= 12
                    and abs(len(a)-len(b)) <= .18 * max(len(a), len(b))
                    and SequenceMatcher(None, a, b, autojunk=False).ratio() >= .91):
                parent[root(k)] = root(other)
        messages[a] = k

    groups = defaultdict(list)
    for k in sorted(rows):
        groups[root(k)].append(k)
    return groups


def split(rows):
    groups = conversation_groups(rows)
    counts = {g: Counter(f for k in keys for f in features(k, rows[k]))
              for g, keys in groups.items()}
    target = Counter(f for k in rows for f in features(k, rows[k]))
    rng = random.Random(42)
    best = float("inf")
    for _ in range(4000):
        totals = Counter()
        candidate = set()
        for g in rng.sample(list(groups), len(groups)):
            if totals["total"] >= round(.30 * len(rows)):
                break
            totals.update(counts[g])
            candidate.update(groups[g])
        loss = sum((totals[f] - .30*n)**2/n for f, n in target.items())
        if loss < best:
            best, test = loss, candidate
    return {"seed": 42, "groups": len(groups), "dev": sorted(rows.keys()-test),
            "test": sorted(test)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = data()
    manifest = split(rows)
    with (OUT / "split.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
    for part in ("dev", "test"):
        print(part, Counter(f for k in manifest[part] for f in features(k, rows[k])))


def partition_ids(part):
    """Read the original frozen IDs without deriving a new split."""
    manifest = json.loads((ROOT/"results/study/split.json").read_text())
    return {tuple(key) for key in manifest[part]}
