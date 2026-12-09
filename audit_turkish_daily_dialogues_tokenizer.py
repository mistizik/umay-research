#!/usr/bin/env python3
"""Measure pinned Mistral-Nemo token lengths and assistant targets for the dialogue candidate."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer

def audit_split(path, tokenizer, max_length, expected_hash, encode_conversation):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise ValueError(f"prepared split hash mismatch: {path.name}")
    lengths, rows, target_tokens, assistant_turns = [], 0, 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows += 1
        assistant_turns += sum(message["role"] == "assistant" for message in row["messages"])
        encoded = encode_conversation(row["messages"], tokenizer, max_length)
        if encoded is None:
            raise ValueError(f"example has no assistant target: {path.name} row {rows}")
        ids, labels = encoded
        lengths.append(len(ids))
        target_tokens += sum(value != -100 for value in labels)
    return {
        "rows": rows, "prepared_sha256": digest, "encoded_rows": len(lengths),
        "assistant_turns": assistant_turns, "assistant_target_tokens": target_tokens,
        "input_tokens": {
            "min": min(lengths), "median": statistics.median(lengths),
            "p95": sorted(lengths)[int(.95 * (len(lengths) - 1))], "max": max(lengths),
        },
        "at_or_over_max_length": sum(length >= max_length for length in lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    try:
        from train_umay_12b_qlora import MODEL, MODEL_REVISION, encode_conversation
    except ModuleNotFoundError as exc:
        if exc.name != "train_umay_12b_qlora":
            raise
        parser.error("set PYTHONPATH to the separate mistizik/umay checkout")
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    report = {
        "dataset": manifest["dataset"], "dataset_revision": manifest["revision"],
        "tokenizer_model": MODEL, "tokenizer_revision": MODEL_REVISION,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__, "max_length": args.max_length,
        "masking": "only assistant message bodies and their end-of-turn tokens contribute to loss",
        "splits": {},
    }
    for name, filename, key in (("train", "train.jsonl", "train_sha256"),
                                ("eval", "eval.jsonl", "eval_sha256"),
                                ("test", "test.jsonl", "test_sha256")):
        report["splits"][name] = audit_split(
            args.prepared_dir / filename, tokenizer, args.max_length, manifest["selected"][key], encode_conversation
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"rows": values["rows"], "tokens": values["input_tokens"],
                             "assistant_target_tokens": values["assistant_target_tokens"]}
                      for name, values in report["splits"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
