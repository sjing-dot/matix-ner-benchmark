"""Check frozen membership, development schemas, synthetic data and leakage offline."""
import argparse
from evaluation.development import development
from training.synthetic import DATA, SPLITS, check, read, sha
from training import synthetic_validate as validation
from generate_dataset import SOURCE, DEST, assemble


def validate():
    dev = development()
    tasks, original, _ = validation.verify(DATA)
    registry, samples = validation.load(DEST)
    check(tasks==registry, "V2 task definitions changed")
    manifest = read(DEST/"generation_manifest.json")
    check(sha(DATA/"generation_manifest.json")==manifest["base_manifest_sha256"], "V1 manifest changed")
    for directory, name in [(SOURCE,"sources"),(DEST,"files"),(DEST.parent/"native","native")]:
        for filename, expected in manifest[name].items():
            if name=="native" and filename=="compatibility.csv":
                continue  # generated diagnostics are not runtime inputs
            check(sha(directory/filename)==expected, f"Changed {filename}")
    regenerated, changes = assemble(tasks,original)
    check(regenerated==samples and len(changes)==manifest["modified"], "V2 reproduction failed")
    _, hits = validation.compare(samples)
    check(not hits, f"{len(hits)} possible leakage pairs")
    definitions = {(key,slot) for key,t in tasks.items() for slot in t["inputs"]}
    for split in SPLITS:
        for category in ("expected","absent"):
            covered = {(m["task_key"],k) for r,m,_ in samples if m["partition"]==split for k in r[category]}
            check(covered==definitions,f"Incomplete {split} {category} coverage")
    print(f"Verified {len(dev)} development requests, {len(tasks)} tasks, "
          f"{len(definitions)} definitions and {len(samples)} V2 requests. No leakage flags.")


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    validate()
