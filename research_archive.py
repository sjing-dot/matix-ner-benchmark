"""Read verified historical artifacts without restoring them into active directories."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results/_recovery/417"
SCHEMA = ROOT / "results/schema_enriched_extraction"


def checked_path(root, name):
    path = root / name
    if not path.is_relative_to(root) or ".." in path.parts or Path(name).is_absolute():
        raise ValueError(f"Invalid archive path: {name}")
    for p in (path, *path.parents):
        if p.is_symlink():
            raise ValueError(f"Refusing symbolic link: {p}")
        if p == root:
            break
    return path


def index():
    return json.loads(checked_path(ROOT, "results/_recovery/417/index.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def original(name, entry, archive):
    if entry["action"] == "deduplicate":
        source = checked_path(ROOT, entry["source"])
        with source.open("rb") as stream:
            stream.seek(entry["offset"])
            data = stream.read(entry["size"])
    else:
        data = archive.read(name)
    if len(data) != entry["size"] or digest(data) != entry["sha"]:
        raise ValueError(f"Historical bytes differ: {name}")
    return data


def zip_path():
    return checked_path(ROOT, "results/_recovery/417/history.zip")


def read_archived(path):
    name = str(path.absolute().relative_to(ROOT))
    entry = index()[name]
    with ZipFile(zip_path()) as z:
        return original(name, entry, z)


def capture_digest(path):
    """The original freeze includes the capture module before the archive hook."""
    name = str(path.absolute().relative_to(ROOT))
    if digest(path.read_bytes()) != index()[name]["active_sha"]:
        raise ValueError(f"Review modified study source: {name}")
    return digest(read_archived(path))


def check_merge(folder, models):
    """Return True for verified existing aggregates. Reject partial rebuilds before opening a writer."""
    tags = ("predictions", "candidate_diagnostics", "field_evidence", "long_values", "out_of_fold_predictions")
    parts = [folder / f"{m}_{tag}.part" for tag in tags for m in models]
    if all(p.is_file() and not p.is_symlink() for p in parts):
        return False
    if any(p.exists() or p.is_symlink() for p in parts):
        raise ValueError("Incomplete shard set. Existing aggregates left intact.")
    entries = index()
    for tag in tags:
        full = folder / f"{tag}.jsonl"
        offset = 0
        if full.is_symlink():
            raise ValueError(full)
        with full.open("rb") as f:
            for model in models:
                name = f"results/schema_enriched_extraction/{model}_{tag}.part"
                item = entries[name]
                if (item["offset"] != offset or Path(item["source"]).name != full.name
                        or digest(f.read(item["size"])) != item["sha"]):
                    raise ValueError(f"Invalid canonical range for {name}")
                offset += item["size"]
            if f.read(1):
                raise ValueError(f"Trailing bytes in {full}")
    return True


def historical_snapshot(current, reference):
    """Compare archived paths to their historical ledger and check amended live files separately.

    Only paths in both the old ledger and the migration inventory can be supplied
    from recovery. Never substitute an archive for missing active inputs.
    """
    if not (ARCHIVE / "index.json").exists():
        return current
    ledger = json.loads(reference.read_text())
    entries = index()
    with ZipFile(zip_path()) as z:
        for key in ledger:
            path = Path(key)
            if path.is_absolute() and not path.is_relative_to(ROOT):
                continue
            name = str(path.relative_to(ROOT) if path.is_absolute() else path)
            if name not in entries:
                continue
            item = entries[name]
            live = checked_path(ROOT, name)
            if item["action"] in ("extend", "update"):
                if digest(live.read_bytes()) != item["active_sha"]:
                    raise ValueError(f"Review modified study source: {name}")
            elif live.exists() or item["action"] == "delete":
                continue
            current[key] = digest(original(name, item, z))
    return current


def recover(destination=None):
    entries = index()
    if destination:
        destination = destination.absolute()
        if any(p.is_symlink() for p in (destination, *destination.parents)):
            raise ValueError("Refusing a linked destination")
        destination.mkdir(exist_ok=False)
    count = 0
    with ZipFile(zip_path()) as z:
        for name, item in entries.items():
            if item["action"] == "delete":
                continue
            data = original(name, item, z)
            count += 1
            if destination:
                path = checked_path(destination, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
    print(f"Verified {count} recoverable files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", type=Path, help="write original files to a new directory only")
    recover(parser.parse_args().restore)
