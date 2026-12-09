"""Prepare a private language-balanced VOA diagnostic on pinned local inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmark_mot_tokenizers import article_hash, load_sample, sha256
from corpus import fingerprint
from plan_original_train_batch import git_directory

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--fit-corpus", type=Path, required=True)
    parser.add_argument("--model-corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive, fit, training = args.archives, args.fit_corpus, args.model_corpus
    output = args.output.resolve()
    if args.output.is_symlink() or any(git_directory(path) for path in output.parents):
        parser.error("write diagnostic text to a new private directory outside Git")
    audit = json.loads((Path(__file__).resolve().parent / "reports/mot-v1.11-source-audit-20261208.json").read_bytes())
    fingerprints = set()
    for corpus in (fit, training):
        manifest = json.loads((corpus / "manifest.json").read_bytes())
        for split in ("train", "validation", "test"):
            path = corpus / (split + ".jsonl")
            if sha256(path) != manifest["files_sha256"][path.name]:
                raise ValueError("fit or model corpus hash mismatch")
            fingerprints.update(fingerprint(row["text"]) for row in map(json.loads, path.open(encoding="utf8")))
    expected = {row["name"]: row["sha256"] for row in audit["archives"]}
    for name, value in expected.items():
        if sha256(archive / name) != value:
            raise ValueError("MOT archive hash mismatch")

    sample = load_sample(archive, modulus=128)
    seen, rows = set(), []
    for lang in ("tr", "en"):
        eligible = sorted((row for row in sample if row["language"] == lang),
                          key=lambda row: article_hash(row["text"]))
        accepted = 0
        for row in eligible:
            full = row["text"]
            text = full if len(full) <= 1100 else full[:1101].rsplit(maxsplit=1)[0]
            fingerprint_excerpt = fingerprint(text)
            if fingerprint(full) in fingerprints or fingerprint_excerpt in fingerprints or fingerprint_excerpt in seen:
                continue
            seen.add(fingerprint_excerpt)
            rows.append({"id": article_hash(text), "language": lang, "kind": "voa_mot_excerpt", "text": text})
            accepted += 1
            if accepted == 96:
                break
        if accepted != 96:
            raise ValueError("insufficient eligible excerpts for each language")
    model_manifest = json.loads((training / "manifest.json").read_bytes())
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    manifest = {"status": "complete", "selected": len(rows), "probe_sha256": hashlib.sha256(payload).hexdigest(),
                "train_sha256": model_manifest["files_sha256"]["train.jsonl"],
                "validation_sha256": model_manifest["files_sha256"]["validation.jsonl"],
                "archive_sha256": expected, "exact_overlap_model_and_fit_full_excerpt": 0,
                "sample": "96 per language, archive filename modulus 128 and stable article-hash order, 1100 characters"}
    output.mkdir(mode=0o700)
    (output / "probe.jsonl").write_bytes(payload)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
