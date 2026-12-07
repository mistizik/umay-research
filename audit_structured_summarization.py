#!/usr/bin/env python3
"""Audit a pinned synthetic Turkish summarization dataset without exporting text."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import unicodedata
from datetime import date
from pathlib import Path

DATASET = "GoktugD/turkish-structured-summarization-1.5m"
REVISION = "8a3abeb962936ed5cada06f3c4a943f193001f3e"
MANIFEST_SHA256 = "c4f64f65894042144446b0d43c58b0797f6d341c1b88707604bfcbc4bf7384f9"
GENERATOR_SHA256 = "38b7e8061db2634a80d7f77ee75d8eeed3bccf7a30e29407dd79fd87f4d5cf6c"
BASE_GENERATOR_SHA256 = "8c0e517cba6a74e5d00ffaa712b30d42b8ac9ba4f3213dd481a5b539ee6fa9f7"
LICENSE_SHA256 = "f84bd7ff452ae783695d45370c97a130c69a853c19decfb65f15206a8d28d445"
PROVENANCE_SHA256 = "92bf7050b47922bddb0d58d5b7d2cd0c779d979fdc4648668c986a9bc7b8d598"
QUALITY_REPORT_SHA256 = "f828392987ddaba74feba991ea3df45ae7af7ffa4abebd44f74bdd9fa845d146"
QUALITY_METRICS_SHA256 = "8ae274367565f570eff95e8ab85b311dec06685594ae01d7d4c2ac5be964f490"
ID_RE = re.compile(r"\bSUM-(?:TR|VA|TE)-\d{7}\b")
EXPECTED_SPLITS = {"train": 1_470_000, "validation": 15_000, "test": 15_000}
TEXT_COLUMNS = ["id", "document", "summary", "domain", "split_name", "source_type",
                "provenance", "generator_version", "generator_sha256", "generation_seed",
                "template_id", "split_group", "record_fingerprint"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonicalize(value):
    if isinstance(value, str):
        value = unicodedata.normalize("NFC", value)
        value = ID_RE.sub("<ID>", value)
        return re.sub(r"\s+", " ", value).strip().casefold()
    if isinstance(value, dict):
        return {key: canonicalize(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [canonicalize(item) for item in value]
    return value


def content_fingerprint(row: dict) -> str:
    content = {key: row[key] for key in ("document", "summary", "domain")}
    payload = json.dumps(canonicalize(content), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def summary_template(row: dict) -> str:
    person, city, organization, obj, _time = row["split_group"].split("|")
    match = re.search(re.escape(obj) + r" kaydını (.+?) kapsamında", row["summary"])
    if not match:
        raise ValueError("summary topic slot missing")
    values = [(row["id"], "<ID>"), (person, "<PERSON>"), (city, "<CITY>"),
              (organization, "<ORGANIZATION>"), (obj, "<OBJECT>"), (match.group(1), "<TOPIC>")]
    result = row["summary"]
    for value, marker in values:
        result = result.replace(value, marker, 1)
    return result


def audit(data_dir: Path, output: Path) -> dict:
    import pyarrow
    import pyarrow.parquet as pq

    manifest_path = data_dir / "generation_metadata.json"
    if file_sha256(manifest_path) != MANIFEST_SHA256:
        raise ValueError("generation_metadata.json does not match the pinned revision")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["rows"] != 1_500_000 or manifest["splits"] != EXPECTED_SPLITS:
        raise ValueError("pinned manifest row counts differ from this audit definition")
    source_hashes = {
        "LICENSE": LICENSE_SHA256,
        "PROVENANCE.md": PROVENANCE_SHA256,
        "QUALITY_REPORT.md": QUALITY_REPORT_SHA256,
        "quality_metrics.json": QUALITY_METRICS_SHA256,
        "generation/generate_quality_suite.py": GENERATOR_SHA256,
        "generation/generate_large_suite.py": BASE_GENERATOR_SHA256,
    }
    for name, expected in source_hashes.items():
        if file_sha256(data_dir / name) != expected:
            raise ValueError(f"{name} does not match the pinned source hash")

    expected_files = {item["path"]: item for item in manifest["files"]}
    actual_files = {path.relative_to(data_dir).as_posix(): path
                    for path in (data_dir / "data").glob("*.parquet")}
    if set(actual_files) != set(expected_files):
        raise ValueError("local Parquet files do not match the pinned manifest")

    publisher_metrics = json.loads((data_dir / "quality_metrics.json").read_text(encoding="utf-8"))
    if publisher_metrics.get("independent_human_review") is not False:
        raise ValueError("publisher quality metrics do not match the expected no-human-review claim")
    counts = collections.Counter()
    ids, fingerprints = set(), set()
    template_ids = collections.defaultdict(set)
    summary_templates = collections.defaultdict(set)
    group_ids = collections.defaultdict(set)
    template_counts = collections.Counter()
    fingerprint_errors = provenance_errors = split_errors = fact_errors = sentence_errors = 0
    error_fingerprints = []
    file_reports = []
    document_min = summary_min = float("inf")
    document_max = summary_max = 0

    for relpath, meta in expected_files.items():
        path = actual_files[relpath]
        digest = file_sha256(path)
        if digest != meta["sha256"] or path.stat().st_size != meta["bytes"]:
            raise ValueError(f"{relpath} does not match pinned size/SHA-256")
        split = meta["split"]
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != meta["rows"]:
            raise ValueError(f"{relpath} row count does not match manifest")
        shard_rows = 0
        for batch in parquet.iter_batches(columns=TEXT_COLUMNS, batch_size=8192):
            for row in batch.to_pylist():
                counts[split] += 1
                shard_rows += 1
                row_id = row["id"]
                fp = row["record_fingerprint"]
                ids.add(row_id)
                fingerprints.add(fp)
                template_ids[split].add(row["template_id"])
                group_ids[split].add(row["split_group"])
                template_counts[(split, row["template_id"])] += 1
                document_min = min(document_min, len(row["document"]))
                document_max = max(document_max, len(row["document"]))
                summary_min = min(summary_min, len(row["summary"]))
                summary_max = max(summary_max, len(row["summary"]))

                if content_fingerprint(row) != fp:
                    fingerprint_errors += 1
                if (row["split_name"] != split or row["source_type"] != "synthetic_rule_based" or
                        row["provenance"] != "synthetic://GoktugD/turkish-nlp-suite/v2" or
                        row["generator_version"] != "2.0.0" or
                        row["generator_sha256"] != GENERATOR_SHA256 or
                        row["generation_seed"] != 20260811 or
                        row["domain"] != "constructed_operations"):
                    provenance_errors += 1
                prefix = {"train": "SUM-TR-", "validation": "SUM-VA-", "test": "SUM-TE-"}[split]
                if not row_id.startswith(prefix) or not ID_RE.fullmatch(row_id):
                    split_errors += 1
                if not row["template_id"].startswith(f"{DATASET.split('/')[-1]}:{split}:context-"):
                    split_errors += 1
                try:
                    summary_templates[split].add(summary_template(row))
                except ValueError:
                    fact_errors += 1
                    if len(error_fingerprints) < 20:
                        error_fingerprints.append(fp)
                else:
                    person, city, organization, obj, _time = row["split_group"].split("|")
                    topic_match = re.search(re.escape(obj) + r" kaydını (.+?) kapsamında", row["summary"])
                    facts = [person, city, organization, obj, topic_match.group(1) if topic_match else ""]
                    if (not topic_match or row_id not in row["document"] or row_id not in row["summary"] or
                            any(not value or value not in row["document"] or value not in row["summary"]
                                for value in facts)):
                        fact_errors += 1
                        if len(error_fingerprints) < 20:
                            error_fingerprints.append(fp)
                if len(re.split(r"(?<=[.!?])\s+", row["document"].strip())) != 3:
                    sentence_errors += 1
        file_reports.append({"file": relpath, "split": split, "rows": shard_rows,
                             "bytes": path.stat().st_size, "sha256": digest})

    if counts != collections.Counter(EXPECTED_SPLITS):
        raise ValueError(f"observed split counts mismatch: {dict(counts)}")
    if len(ids) != manifest["rows"] or len(fingerprints) != manifest["rows"]:
        raise ValueError("duplicate or missing IDs/content fingerprints")
    styles = {split: sorted(int(item.rsplit("context-", 1)[1]) for item in names)
              for split, names in template_ids.items()}
    style_overlap = {f"{a}_{b}": sorted(set(styles[a]) & set(styles[b]))
                     for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    if any(style_overlap.values()):
        split_errors += 1

    failures = fingerprint_errors + provenance_errors + split_errors + fact_errors + sentence_errors
    report = {
        "date": str(date.today()), "dataset": DATASET, "hub_revision": REVISION,
        "audit_script_sha256": file_sha256(Path(__file__)),
        "manifest_sha256": MANIFEST_SHA256, "generator_sha256": GENERATOR_SHA256,
        "base_generator_sha256": BASE_GENERATOR_SHA256,
        "license_file_sha256": LICENSE_SHA256, "provenance_file_sha256": PROVENANCE_SHA256,
        "publisher_quality_report_sha256": QUALITY_REPORT_SHA256,
        "publisher_quality_metrics_sha256": QUALITY_METRICS_SHA256,
        "publisher_independent_human_review": publisher_metrics["independent_human_review"],
        "pyarrow_version": pyarrow.__version__, "rows": dict(counts),
        "total_rows": sum(counts.values()), "unique_ids": len(ids),
        "unique_content_fingerprints": len(fingerprints), "files": file_reports,
        "context_template_ids_by_split": styles,
        "context_template_id_overlap": style_overlap,
        "normalized_summary_template_count_by_split": {
            split: len(values) for split, values in summary_templates.items()},
        "summary_template_counts": {
            f"{split}:{template}": count for (split, template), count in sorted(template_counts.items())},
        "distinct_split_groups_by_split": {split: len(values) for split, values in group_ids.items()},
        "split_group_repetitions_by_split": {
            split: counts[split] - len(values) for split, values in group_ids.items()},
        "independent_checks": {
            "manifest_sizes_and_sha256": "all matched pinned generation_metadata.json",
            "content_fingerprint": "recomputed from NFC-normalized, casefolded document/summary/domain with IDs masked",
            "summary_fact_presence": "person, city, organization, object and topic must occur in both source and target; ID must occur in both",
            "document_sentence_count": "exactly three sentences by terminal punctuation split",
        },
        "errors": {"fingerprint": fingerprint_errors, "provenance": provenance_errors,
                    "split": split_errors, "summary_fact_presence": fact_errors,
                    "document_sentence_count": sentence_errors,
                    "sample_record_fingerprints": error_fingerprints},
        "document_character_range": [document_min, document_max],
        "summary_character_range": [summary_min, summary_max],
        "audit_status": "passed" if failures == 0 else "failed",
        "training_assessment": "specialized synthetic summarization SFT candidate only; not broad-language pretraining evidence",
        "limitations": [
            "Publisher claims CC0-1.0 and deterministic synthetic generation; this is not legal advice or a rights opinion.",
            "Automated slot consistency does not establish natural Turkish quality, useful summary selection, or human preference.",
            "One normalized target template per split is narrow task behavior even though input context template IDs are split-disjoint.",
            "No model was trained; dataset utility and transfer to real invoices, public-sector documents, or conversation remain unmeasured.",
            "The publisher quality report says independent human review was not performed.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.data_dir, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["audit_status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
