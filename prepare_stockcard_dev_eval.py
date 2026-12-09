#!/usr/bin/env python3
"""Convert only the pinned workshop-stock v2 validation split to a private dev fixture.

This is evaluation-only. It does not approve the source for training or release.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARK = "stockcard-v2-development"
SOURCE_SCHEMA = "mistizik/workshop-stock-candidate-v2"
SOURCE_STATUS = "unreviewed_synthetic_candidate_not_approved_for_training"
SOURCE_MANIFEST_SHA256 = "fc05122470eb056bd94443743b19f4c60009c927e93397afeb52771b727e40b9"
SOURCE_VALIDATION_BYTES = 17239
SOURCE_VALIDATION_SHA256 = "a76a7c199b2870d818f25cc2e9a99d19fdf7430c4c1d054cb869f332bd94a426"
EXPECTED_ROWS = 48
LANGUAGES = {"tr", "en"}
INTENTS = {"lookup", "remaining", "absent"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl_bytes(data):
    rows = []
    for line_no, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid JSONL row {line_no}") from error
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row {line_no} must be an object")
        rows.append(value)
    return rows


def convert_rows(rows):
    """Build paired cases: only the request reaches the model; gold stays metadata."""
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"validation split must contain exactly {EXPECTED_ROWS} rows")
    cases, seen, grid = [], set(), set()
    for row in rows:
        source_id = row.get("id")
        if not isinstance(source_id, str) or not source_id.startswith("validation/"):
            raise ValueError("only validation-split records are accepted")
        bits = source_id.split("/")
        if len(bits) != 3 or not bits[1].isdigit():
            raise ValueError("invalid validation record ID")
        language, intent = row.get("language"), row.get("family")
        if language not in LANGUAGES or intent not in INTENTS or bits[2] != intent:
            raise ValueError("unknown language/intent or ID-label mismatch")
        if source_id in seen:
            raise ValueError("duplicate source record ID")
        seen.add(source_id)
        grid.add((language, intent))
        messages = row.get("messages")
        if (not isinstance(messages, list) or len(messages) != 2
                or messages[0].get("role") != "user"
                or messages[1].get("role") != "assistant"
                or not isinstance(messages[0].get("content"), str)
                or not messages[0]["content"].strip()
                or not isinstance(messages[1].get("content"), str)
                or not messages[1]["content"].strip()):
            raise ValueError("source records must have one nonempty user request and assistant reference")
        expected = messages[1]["content"]
        # umay_chat_eval.check uses re.IGNORECASE; the scoped flag disables it for exact gold matching.
        pattern = r"\A\s*(?-i:" + re.escape(expected) + r")\s*\Z"
        cases.append({
            "case_id": "dev-stock-v2/" + source_id,
            "benchmark_version": BENCHMARK,
            "category": f"{language}_{intent}",
            "language": language,
            "intent": intent,
            "source_case_id": source_id,
            "messages": [{"role": "user", "content": messages[0]["content"]}],
            "expected_output": expected,
            "checks": [{"type": "regex", "pattern": pattern}],
            "manual_dimensions": ["correctness", "naturalness", "instruction_following"],
        })
    if grid != {(language, intent) for language in LANGUAGES for intent in INTENTS}:
        raise ValueError("validation split must cover both languages and all three intents")
    return cases


def verify_source_bytes(manifest_bytes, validation_bytes):
    if sha256(manifest_bytes) != SOURCE_MANIFEST_SHA256:
        raise ValueError("candidate manifest SHA-256 is not the pinned v2 manifest")
    if len(validation_bytes) != SOURCE_VALIDATION_BYTES or sha256(validation_bytes) != SOURCE_VALIDATION_SHA256:
        raise ValueError("validation split bytes/hash do not match the pinned v2 split")
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != SOURCE_SCHEMA or manifest.get("status") != SOURCE_STATUS:
        raise ValueError("candidate schema/status does not match the pinned v2 candidate")
    if manifest.get("usage_status") != "private candidate only; no authorization for training or distribution":
        raise ValueError("source usage status changed; refusing conversion")
    declared = manifest.get("outputs", {}).get("validation.jsonl", {})
    if declared != {"bytes": SOURCE_VALIDATION_BYTES, "sha256": SOURCE_VALIDATION_SHA256}:
        raise ValueError("manifest does not declare the exact pinned validation artifact")
    return manifest


def load_pinned_candidate(candidate_dir):
    candidate_dir = Path(candidate_dir)
    if candidate_dir.is_symlink():
        raise ValueError("candidate directory cannot be a symlink")
    root = candidate_dir.resolve(strict=True)
    manifest_path, validation_path = root / "manifest.json", root / "validation.jsonl"
    if manifest_path.is_symlink() or validation_path.is_symlink():
        raise ValueError("candidate manifest/split cannot be symlinks")
    manifest_bytes = manifest_path.read_bytes()
    validation_bytes = validation_path.read_bytes()
    manifest = verify_source_bytes(manifest_bytes, validation_bytes)
    rows = read_jsonl_bytes(validation_bytes)
    cases = convert_rows(rows)
    return manifest, validation_bytes, cases


def require_private_new_output(output_dir):
    output = Path(output_dir).expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError("output path must be new; existing data is never overwritten")
    if not output.name or output.name in {".", ".."} or not output.parent.is_dir():
        raise ValueError("output parent must already exist")
    parent = output.parent.resolve(strict=True)
    resolved = parent / output.name
    if resolved.is_relative_to(ROOT):
        raise ValueError("evaluation output must be outside the research Git checkout")
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    probe = subprocess.run(["git", "-C", str(parent), "rev-parse", "--is-inside-work-tree"],
                          env=env, capture_output=True, text=True)
    if probe.returncode == 0:
        raise ValueError("evaluation output must be outside every Git working tree")
    if "not a git repository (or any of the parent directories)" not in probe.stderr:
        raise ValueError("could not verify that the output path is outside Git")
    return resolved


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
                    for row in rows)


def materialize(candidate_dir, output_dir, benchmark):
    if benchmark != BENCHMARK:
        raise ValueError(f"benchmark must be explicitly named {BENCHMARK}")
    output = require_private_new_output(output_dir)
    manifest, validation_bytes, cases = load_pinned_candidate(candidate_dir)
    cases_bytes = jsonl_bytes(cases)
    tool_bytes = Path(__file__).read_bytes()
    output_manifest = {
        "benchmark_version": BENCHMARK,
        "status": "private_local_development_eval_only",
        "source_status": manifest["status"],
        "source_usage_status": manifest["usage_status"],
        "source_schema": SOURCE_SCHEMA,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "source_split": "validation",
        "source_split_bytes": len(validation_bytes),
        "source_split_sha256": SOURCE_VALIDATION_SHA256,
        "case_count": len(cases),
        "category_counts": {
            f"{language}_{intent}": sum(case["category"] == f"{language}_{intent}" for case in cases)
            for language in sorted(LANGUAGES) for intent in sorted(INTENTS)
        },
        "cases_sha256": sha256(cases_bytes),
        "converter_sha256": sha256(tool_bytes),
        "limitations": [
            "Development-only evaluation conversion; not a blind or final test set.",
            "Private evaluation authorization does not approve training, redistribution, or rights clearance.",
            "Gold references are separate fields and are excluded from model input messages.",
        ],
    }
    manifest_bytes = (json.dumps(output_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output.mkdir(mode=0o700, exist_ok=False)
    with (output / "cases.jsonl").open("xb") as stream:
        stream.write(cases_bytes)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(manifest_bytes)
    return output_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, choices=[BENCHMARK])
    args = parser.parse_args(argv)
    try:
        result = materialize(args.candidate_dir, args.output_dir, args.benchmark)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(json.dumps({key: result[key] for key in (
        "benchmark_version", "status", "source_manifest_sha256", "source_split_sha256",
        "case_count", "cases_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
