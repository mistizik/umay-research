#!/usr/bin/env python3
"""Audit a pinned Ethosoft Turkish corpus snapshot without exporting row text."""
import argparse
import hashlib
import json
from pathlib import Path

COPYRIGHT = r"(?i)(?:©|\bcopyright\b|tüm hakları saklıdır|all rights reserved|izinsiz (?:olarak )?(?:kopyalanamaz|yayınlanamaz))"
HTML = r"(?i)<\s*/?\s*(?:html|body|p|div|a|br|script|style)\b"
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
MOBILE = r"(?:\+90[\s-]*)?0?5\d{2}[\s()-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}"
TCKN = r"(?i)(?:t\.?\s*c\.?\s*(?:kimlik(?:\s*(?:no|numarası|numarasi))?|no)|kimlik\s*(?:no|numarası|numarasi))\s*[:#.-]?\s*\d{11}"
TAX_ID = r"(?i)\b(?:vkn|vergi\s*(?:no|numarası|numarasi))\s*[:#.-]?\s*\d{10}"
TR_CHARS = r"[çğıöşüÇĞİÖŞÜ]"


def audit(root: Path) -> dict:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    def file_sha256(path: Path) -> str:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest_hash = file_sha256(root / "manifest.json")
    files = manifest["files"]
    counts = {}
    sources, splits, fields = {}, {}, {}
    hash_arrays, sampled_lengths = [], []
    expected_rows = 0
    parquet_files = []
    for item in files:
        path = root / item["path"]
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"size mismatch: {item['path']}")
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {item['path']}")
        parquet = pq.ParquetFile(path)
        missing = {"text", "source_dataset", "source_split", "source_field", "text_hash", "n_chars", "n_words"} - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"missing columns in {item['path']}: {sorted(missing)}")
        expected_rows += parquet.metadata.num_rows
        parquet_files.append((item, parquet))

    stride = max(1, expected_rows // 10_000)
    def count(mask):
        value = pc.sum(pc.cast(mask, pa.int64())).as_py()
        return value or 0

    def add_values(target, array):
        for item in pc.value_counts(array).to_pylist():
            if item["values"] is not None:
                key = str(item["values"])
                target[key] = target.get(key, 0) + item["counts"]

    def add(target, name, amount):
        target[name] = target.get(name, 0) + amount

    row_idx = 0
    for item, parquet in parquet_files:
        file_rows = 0
        for batch in parquet.iter_batches(batch_size=4096, columns=["text", "source_dataset", "source_split", "source_field", "text_hash", "n_chars", "n_words"]):
            text = batch.column("text")
            text_len = pc.utf8_length(text)
            empty = pc.equal(pc.utf8_trim_whitespace(text), "")
            email = pc.match_substring_regex(text, EMAIL)
            mobile = pc.match_substring_regex(text, MOBILE)
            tckn = pc.match_substring_regex(text, TCKN)
            tax_id = pc.match_substring_regex(text, TAX_ID)
            any_pii = pc.or_(pc.or_(email, mobile), pc.or_(tckn, tax_id))
            add(counts, "rows", len(batch))
            add(counts, "non_text_or_null", text.null_count)
            add(counts, "empty_text", count(empty))
            add(counts, "turkish_specific_char_rows", count(pc.match_substring_regex(text, TR_CHARS)))
            add(counts, "privacy_rows_any_pattern", count(any_pii))
            add(counts, "privacy_email", count(email))
            add(counts, "privacy_tr_mobile", count(mobile))
            add(counts, "privacy_tr_identity_label", count(tckn))
            add(counts, "privacy_tax_id_label", count(tax_id))
            add(counts, "copyright_signal_rows", count(pc.match_substring_regex(text, COPYRIGHT)))
            add(counts, "html_signal_rows", count(pc.match_substring_regex(text, HTML)))
            add(counts, "n_chars_mismatch", count(pc.not_equal(text_len, batch.column("n_chars"))))
            words = pc.list_value_length(pc.utf8_split_whitespace(text))
            words = pc.if_else(empty, 0, words)
            add(counts, "n_words_mismatch", count(pc.not_equal(words, batch.column("n_words"))))
            hashes = batch.column("text_hash")
            add(counts, "missing_text_hash", hashes.null_count + count(pc.equal(hashes, "")))
            hash_arrays.append(hashes)
            add_values(sources, batch.column("source_dataset"))
            add_values(splits, batch.column("source_split"))
            add_values(fields, batch.column("source_field"))
            sample_indices = list(range(((-row_idx) % stride), len(batch), stride))
            if sample_indices:
                sampled_lengths.extend(pc.take(text_len, pa.array(sample_indices)).to_pylist())
            file_rows += len(batch)
            row_idx += len(batch)
        if file_rows != pq.ParquetFile(root / item["path"]).metadata.num_rows:
            raise ValueError(f"row count mismatch: {item['path']}")

    hash_array = pa.concat_arrays(hash_arrays)
    hash_count = len(hash_array) - hash_array.null_count
    counts["repeated_publisher_text_hash_rows"] = hash_count - pc.count_distinct(hash_array).as_py()
    sampled_lengths.sort()
    def percentile(p):
        return sampled_lengths[min(len(sampled_lengths) - 1, int((len(sampled_lengths) - 1) * p))] if sampled_lengths else None

    return {
        "dataset": manifest["dataset"],
        "revision": manifest["revision"],
        "manifest_sha256": manifest_hash,
        "manifest_files": len(files),
        "manifest_bytes": sum(item["bytes"] for item in files),
        "file_hashes_verified": True,
        "counts": dict(counts),
        "source_dataset_rows": dict(sorted(sources.items())),
        "source_split_rows": dict(sorted(splits.items())),
        "source_field_rows": dict(sorted(fields.items())),
        "sampled_text_length_chars": {"n": len(sampled_lengths), "p50": percentile(.5), "p95": percentile(.95), "max_sample": max(sampled_lengths) if sampled_lengths else None},
        "limitations": [
            "Privacy patterns are limited heuristics, not a comprehensive PII audit.",
            "Copyright phrases are risk signals, not legal conclusions or a source-rights audit.",
            "Turkish-specific letters are not a language-identification test.",
            "Duplicate counts use publisher text_hash only; the hash algorithm was not verified here.",
            "No semantic quality, benchmark contamination, upstream license-chain, or human review was performed.",
            "No text samples are retained in this report.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source_dir)
    assert result["file_hashes_verified"] and result["counts"]["rows"] > 0
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
