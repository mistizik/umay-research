import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_stockcard_dev_eval as converter
from generate_umay_chat_predictions import input_messages
from umay_chat_eval import check


def sample_rows():
    rows = []
    for language in ("tr", "en"):
        for intent in ("lookup", "remaining", "absent"):
            for index in range(8):
                scenario = index + (0 if language == "tr" else 8)
                source_id = f"validation/{scenario:03d}/{intent}"
                rows.append({
                    "id": source_id, "language": language, "family": intent,
                    "messages": [
                        {"role": "user", "content": f"{language} request {index} {intent}"},
                        {"role": "assistant", "content": f"gold-{language}-{intent}-{index}"},
                    ],
                })
    return rows


def candidate_files():
    validation = b"".join((json.dumps(row) + "\n").encode() for row in sample_rows())
    manifest = {
        "schema": converter.SOURCE_SCHEMA,
        "status": converter.SOURCE_STATUS,
        "usage_status": "private candidate only; no authorization for training or distribution",
        "outputs": {"validation.jsonl": {"bytes": len(validation), "sha256": hashlib.sha256(validation).hexdigest()}},
    }
    manifest_bytes = (json.dumps(manifest) + "\n").encode()
    return manifest_bytes, validation


class StockcardDevEvalTests(unittest.TestCase):
    def test_exact_private_pair_conversion_and_reference_exclusion(self):
        cases = converter.convert_rows(sample_rows())
        self.assertEqual(len(cases), 48)
        self.assertEqual({case["benchmark_version"] for case in cases}, {converter.BENCHMARK})
        self.assertEqual({case["category"] for case in cases},
                         {f"{lang}_{intent}" for lang in ("tr", "en") for intent in ("lookup", "remaining", "absent")})
        case = cases[0]
        self.assertEqual(case["messages"], [{"role": "user", "content": "tr request 0 lookup"}])
        self.assertEqual(input_messages(case), case["messages"])
        self.assertNotIn(case["expected_output"], json.dumps(case["messages"], ensure_ascii=False))
        spec = case["checks"][0]
        self.assertTrue(check(case["expected_output"], spec))
        self.assertFalse(check("prefix " + case["expected_output"], spec))
        self.assertFalse(check(case["expected_output"].upper(), spec))

    def test_rejects_wrong_split_duplicate_and_malformed_rows(self):
        rows = sample_rows()
        rows[0]["id"] = "train/000/lookup"
        with self.assertRaisesRegex(ValueError, "validation-split"):
            converter.convert_rows(rows)
        rows = sample_rows()
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            converter.convert_rows(rows)
        rows = sample_rows()
        rows[0]["messages"][1]["role"] = "user"
        with self.assertRaisesRegex(ValueError, "assistant reference"):
            converter.convert_rows(rows)

    def test_deterministic_serialization(self):
        rows = sample_rows()
        first = converter.jsonl_bytes(converter.convert_rows(rows))
        second = converter.jsonl_bytes(converter.convert_rows(rows))
        self.assertEqual(first, second)

    def test_pinned_manifest_and_validation_bytes_required(self):
        manifest_bytes, validation_bytes = candidate_files()
        with patch.object(converter, "SOURCE_MANIFEST_SHA256", hashlib.sha256(manifest_bytes).hexdigest()), \
             patch.object(converter, "SOURCE_VALIDATION_BYTES", len(validation_bytes)), \
             patch.object(converter, "SOURCE_VALIDATION_SHA256", hashlib.sha256(validation_bytes).hexdigest()):
            verified = converter.verify_source_bytes(manifest_bytes, validation_bytes)
            self.assertEqual(verified["schema"], converter.SOURCE_SCHEMA)
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                converter.verify_source_bytes(manifest_bytes + b" ", validation_bytes)
            with self.assertRaisesRegex(ValueError, "validation split bytes/hash"):
                converter.verify_source_bytes(manifest_bytes, validation_bytes + b" ")

    def test_new_private_output_only_and_git_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = converter.require_private_new_output(root / "new-eval")
            self.assertEqual(output, root / "new-eval")
            output.mkdir()
            with self.assertRaisesRegex(ValueError, "must be new"):
                converter.require_private_new_output(output)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            with self.assertRaisesRegex(ValueError, "outside every Git"):
                converter.require_private_new_output(repo / "eval")

    def test_wrong_benchmark_name_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "benchmark must be explicitly named"):
                converter.materialize(root, root / "new", "other")
            self.assertFalse((root / "new").exists())


if __name__ == "__main__":
    unittest.main()
