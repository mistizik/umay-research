import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from run_umay_qwen_nf4_pair import (
    MODE, QWEN_4B_MODEL, QWEN_4B_REVISION, OFFLINE, arm_commands, checked_predictions,
    fixture_info, paired_counts, preflight, run_pair,
)


class PairedEvalTests(unittest.TestCase):
    cases = {"t": "tr_example", "e": "en_example"}
    fixture = Path("/private/frozen.jsonl")
    adapter = Path("/private/adapt ; not shell")
    output = Path("/private/new-pair")
    args = SimpleNamespace(plan=True, cases_sha256="a" * 64, timeout_seconds=4)

    def predictions(self, adapter):
        provenance = dict(model=QWEN_4B_MODEL, revision=QWEN_4B_REVISION,
                          cases_sha256="a" * 64, inference_mode=MODE, adapter_sha256=adapter,
                          max_new_tokens=32, disable_thinking=True, do_sample=False,
                          runtime={"torch": "x", "transformers": "y"},
                          chat_template_sha256="c" * 64, output="not exposed")
        return [{"case_id": key, **provenance} for key in self.cases]

    def test_plan_has_two_pinned_argv_groups_and_never_launches_or_writes(self):
        prepared = (self.fixture, self.adapter, self.output, self.cases, "private-1", "b" * 64)
        with patch("run_umay_qwen_nf4_pair.subprocess.run") as launch, \
                patch("run_umay_qwen_nf4_pair.Path.mkdir") as mkdir:
            result = run_pair(self.args, prepared)
        launch.assert_not_called()
        mkdir.assert_not_called()
        self.assertEqual(result["status"], "plan")
        self.assertEqual(result["adapter_sha256"], "b" * 64)
        self.assertEqual(OFFLINE["HF_HUB_OFFLINE"], "1")
        base, adapted = result["commands"]["base"][0], result["commands"]["adapted"][0]
        self.assertEqual(base[:-2], adapted[:-4])
        self.assertIn("--qwen-nf4", base)
        self.assertIn("--disable-thinking", base)
        self.assertEqual(adapted[-4:-2], ["--adapter", str(self.adapter)])
        self.assertNotEqual(base[-1], adapted[-1])
        self.assertNotEqual(result["commands"]["base"][1][-1],
                            result["commands"]["adapted"][1][-1])

    def test_pair_rejects_wrong_adapter_or_digest_and_duplicate_rows(self):
        self.assertEqual(checked_predictions(self.predictions(None), self.cases, "a"*64, None),
                         checked_predictions(self.predictions("b"*64), self.cases, "a"*64, "b"*64))
        with self.assertRaisesRegex(ValueError, "provenance"):
            checked_predictions(self.predictions(None), self.cases, "a"*64, "b"*64)
        with self.assertRaisesRegex(ValueError, "provenance"):
            checked_predictions(self.predictions(None), self.cases, "d"*64, None)
        duplicate = self.predictions(None)
        duplicate[1]["case_id"] = duplicate[0]["case_id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            checked_predictions(duplicate, self.cases, "a"*64, None)

    def test_preflight_rejects_missing_frozen_fixture(self):
        args = SimpleNamespace(cases=self.fixture, adapter=self.adapter, output_dir=self.output,
                               cases_sha256="a"*64)
        with patch("run_umay_qwen_nf4_pair.Path.exists", return_value=False), \
                patch("run_umay_qwen_nf4_pair.Path.is_symlink", return_value=False), \
                patch("run_umay_qwen_nf4_pair.Path.is_dir", return_value=True), \
                patch("run_umay_qwen_nf4_pair.Path.is_file",
                      lambda path: path.name in {"generate_umay_chat_predictions.py", "umay_chat_eval.py"}):
            with self.assertRaisesRegex(ValueError, "fixture is missing"):
                preflight(args)

    def test_counts_are_paired_by_language_without_outputs(self):
        data = [{"case_id": key, "category": cat, "benchmark_version": "v"}
                for key, cat in self.cases.items()]
        self.assertEqual(fixture_info(data), (self.cases, "v"))
        counts = paired_counts(self.cases, {"t": False, "e": True}, {"t": True, "e": False})
        self.assertEqual(counts["tr"]["improved"], 1)
        self.assertEqual(counts["en"]["regressed"], 1)
        self.assertNotIn("not exposed", json.dumps(counts))


if __name__ == "__main__":
    unittest.main()
