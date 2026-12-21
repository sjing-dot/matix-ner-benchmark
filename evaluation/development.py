"""Read the isolated development export and split metadata, never the mixed corpus."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/development"
MODELS = json.loads((ROOT/"schemas/models.json").read_text())


def development():
    for filename, expected in json.loads((DATA/"checksums.json").read_text()).items():
        with (DATA/filename).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Development file changed: {filename}")
    split = json.loads((DATA/"split.json").read_text())
    allowed = set(map(tuple, split["dev"]))
    reserved = set(map(tuple, split["test"]))
    if len(allowed)!=273 or len(reserved)!=117 or allowed & reserved:
        raise ValueError("Invalid frozen partition membership")
    groups = {tuple(r["key"]):r for r in json.loads((DATA/"groups.json").read_text())}
    if groups.keys()!=allowed or len({g["group"] for g in groups.values()})!=202:
        raise ValueError("Incorrect development groups")
    registry = json.loads((DATA/"schema_registry.json").read_text())["fields"]
    records = []
    seen, owners = set(), {}
    for line in (DATA/"requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["dataset"], r["id"]
        if key not in allowed or key in seen:
            raise ValueError(f"Unexpected development identity {key}")
        seen.add(key)
        g = groups[key]
        fields = r["input_types"]
        task = r["dataset"]+"/"+r["file"][:2]
        if (r["group"]!=g["group"] or r["chain_id"]!=g["chain"]
                or list(fields)!=r["to_extract"] or not r["expected"].keys() <= fields.keys()
                or r["absent"]!=[k for k in fields if k not in r["expected"]]
                or any(registry[task+"."+k]["semantic_type"]!=t for k,t in fields.items())
                or not r["prefixes"].keys() <= fields.keys()
                or not set(r["prefixes"].values()) <= {"new","updated"}
                or any(r[k].keys()!=fields.keys() for k in ("questions","uie_labels"))):
            raise ValueError(f"Invalid schema or group for {key}")
        identities = [("text",r["message"]),("prior",g["group412"])]
        identities.extend(("source",v) for v in g["source"]+g["translation_family"])
        if g["chain"]:
            identities.append(("chain",key[0],g["chain"]))
        if any(owners.setdefault(i,g["group"])!=g["group"] for i in identities):
            raise ValueError(f"Related requests separated at {key}")
        records.append(r)
    totals = (sum(len(r["input_types"]) for r in records),sum(len(r["expected"]) for r in records),
              sum(len(v) if isinstance(v,list) else 1 for r in records for v in r["expected"].values()))
    if seen!=allowed or totals!=(1262,493,516) or Counter(r["language"] for r in records)!=dict(en=177,ar=76,mixed=20):
        raise ValueError("Incomplete development export")
    return records
