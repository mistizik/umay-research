import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from generate_umay_chat_predictions import (
    QWEN_4B_MODEL, QWEN_4B_REVISION, input_messages, model_load_configuration,
    tree_sha256, validate_qwen_adapter_metadata,
)
from umay_chat_eval import check, score


class UmayChatEvalTest(unittest.TestCase):
    def test_numeric_translation_and_abstention_checks(self):
        self.assertTrue(check("Toplam 135,75 TL.", {"type": "regex", "pattern": r"(?<!\d)135[,.]75(?!\d)"}))
        self.assertTrue(check("I'll submit the documents tomorrow morning.", {"type": "contains_all", "values": ["documents", "tomorrow", "morning"]}))
        self.assertTrue(check("Vergi numarası belgede belirtilmemiş.", {"type": "contains_any", "values": ["belgede yok", "belirtilmemiş"]}))

    def test_repetition_and_format_checks(self):
        self.assertFalse(check("konu konu konu konu konu konu", {"type": "max_repeated_4gram", "value": 1}))
        self.assertFalse(check("- bir\n- iki\n- üç\n- dört", {"type": "max_bullets", "value": 3}))
        self.assertTrue(check("Birinci cümle. İkinci cümle.", {"type": "max_sentences", "value": 2}))

    def test_score_requires_manual_review_and_reports_missing_or_duplicate_ids(self):
        cases = [{"case_id": "a", "category": "greeting", "checks": [{"type": "contains_any", "values": ["merhaba"]}], "manual_dimensions": ["naturalness"]},
                 {"case_id": "b", "category": "translation", "checks": [{"type": "contains_any", "values": ["documents"]}], "manual_dimensions": ["adequacy"]}]
        predictions = [{"case_id": "a", "output": "Merhaba!"}, {"case_id": "a", "output": "Merhaba again"}, {"case_id": "unknown", "output": "x"}]
        result = score(cases, predictions)
        self.assertEqual(result["automated_checks_passed"], 1)
        self.assertEqual(result["missing_predictions"], ["b"])
        self.assertEqual(result["duplicate_prediction_ids"], ["a"])
        self.assertEqual(result["extra_prediction_ids"], ["unknown"])
        self.assertTrue(result["manual_review_required"])
        self.assertFalse(result["case_results"][1]["automated_screen_pass"])

    def test_adapter_tree_hash_is_content_and_path_sensitive_not_mtime_sensitive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a").write_text("one", encoding="utf-8")
            first = tree_sha256(root)
            (root / "a").touch()
            self.assertEqual(tree_sha256(root), first)
            (root / "b").write_text("two", encoding="utf-8")
            self.assertNotEqual(tree_sha256(root), first)

    @staticmethod
    def loading_stubs(cuda):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                                float16="fp16", float32="fp32", bfloat16="bf16")
        transformers = SimpleNamespace(AutoModelForCausalLM="auto", Qwen3_5ForCausalLM="qwen",
                                       BitsAndBytesConfig=lambda **kwargs: kwargs)
        return torch, transformers

    def test_legacy_generator_load_configuration_is_unchanged(self):
        for cuda in (False, True):
            torch, transformers = self.loading_stubs(cuda)
            loader, kwargs = model_load_configuration("sample", "a" * 40, qwen_nf4=False,
                                                      torch=torch, transformers=transformers)
            common = {"revision": "a" * 40, "low_cpu_mem_usage": True}
            expected = {**common, "torch_dtype": "fp32"}
            if cuda:
                expected = {**common, "device_map": "auto", "torch_dtype": "fp16",
                            "attn_implementation": "sdpa"}
            self.assertEqual((loader, kwargs), ("auto", expected))

    def test_qwen_nf4_uses_pinned_gpu_with_same_loading_options_for_both_arms(self):
        torch, transformers = self.loading_stubs(True)
        loader, kwargs = model_load_configuration(QWEN_4B_MODEL, QWEN_4B_REVISION, qwen_nf4=True,
                                                  torch=torch, transformers=transformers)
        self.assertEqual(loader, "qwen")
        self.assertEqual(kwargs, {
            "revision": QWEN_4B_REVISION, "low_cpu_mem_usage": True,
            "device_map": {"": "cuda:0"}, "torch_dtype": "bf16",
            "attn_implementation": "sdpa", "use_kernels": False,
            "quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                    "bnb_4bit_use_double_quant": True,
                                    "bnb_4bit_compute_dtype": "bf16"},
        })
        validate_qwen_adapter_metadata({"base_model_name_or_path": QWEN_4B_MODEL})

    def test_qwen_nf4_rejects_wrong_target_no_cuda_and_mismatched_adapter(self):
        for model, revision, cuda, msg in (
            ("other", QWEN_4B_REVISION, True, "requires the pinned"),
            (QWEN_4B_MODEL, "a" * 40, True, "requires the pinned"),
            (QWEN_4B_MODEL, QWEN_4B_REVISION, False, "requires CUDA"),
        ):
            torch, transformers = self.loading_stubs(cuda)
            with self.assertRaisesRegex(ValueError, msg):
                model_load_configuration(model, revision, qwen_nf4=True,
                                         torch=torch, transformers=transformers)
        for config in ({"base_model_name_or_path": "other"},
                       {"base_model_name_or_path": QWEN_4B_MODEL, "revision": "a" * 40}):
            with self.assertRaisesRegex(ValueError, "adapter metadata"):
                validate_qwen_adapter_metadata(config)

    def test_generation_drops_reference_assistant_answer(self):
        row = {"messages": [{"role": "user", "content": "Soru?"},
                            {"role": "assistant", "content": "ALTIN CEVAP"}]}
        self.assertEqual(input_messages(row), [{"role": "user", "content": "Soru?"}])


if __name__ == "__main__":
    unittest.main()
