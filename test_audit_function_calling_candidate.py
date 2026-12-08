import json
import unittest

from audit_function_calling_candidate import json_schema_issues, summarize_rows


class FunctionCallingCandidateAuditTests(unittest.TestCase):
    def test_schema_checks_required_types_and_unexpected_fields(self):
        schema = {"type": "object", "properties": {"amount": {"type": "number"}},
                  "required": ["amount"], "additionalProperties": False}
        self.assertEqual(json_schema_issues({"amount": 12.5}, schema), [])
        self.assertEqual(json_schema_issues({"amount": "12.5", "secret": True}, schema),
                         ["unknown_property", "type_mismatch"])
        self.assertEqual(json_schema_issues({}, schema), ["required_missing"])

    def test_summary_measures_calls_without_exposing_sample_text(self):
        private = "UNIQUE-RAW-SAMPLE-DO-NOT-STORE"
        tools = [{"type": "function", "function": {"name": "add_amounts", "parameters": {
            "type": "object", "properties": {"amount": {"type": "number"}},
            "required": ["amount"], "additionalProperties": False}}}]
        answers = [{"type": "function", "function": {"name": "add_amounts",
                    "arguments": json.dumps({"amount": 4.5})}}]
        result = summarize_rows([{"tools": json.dumps(tools), "query": private + " şunu topla",
                                 "answers": json.dumps(answers)}])
        encoded = json.dumps(result, ensure_ascii=False)
        self.assertEqual(result["rows_sampled"], 1)
        self.assertEqual(result["metrics"]["rows_with_all_calls_structurally_valid"], 1)
        self.assertEqual(result["metrics"]["queries_with_turkish_specific_characters"], 1)
        self.assertNotIn(private, encoded)

    def test_summary_counts_invalid_arguments_and_unmatched_tools(self):
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
        answers = [{"type": "function", "function": {"name": "missing_tool", "arguments": "[]"}}]
        result = summarize_rows([{"tools": json.dumps(tools), "answers": json.dumps(answers), "query": "kod"}])
        metrics = result["metrics"]
        self.assertEqual(metrics["calls_without_matching_tool"], 1)
        self.assertEqual(metrics["arguments_not_object"], 1)
        self.assertNotIn("rows_with_all_calls_structurally_valid", metrics)


if __name__ == "__main__":
    unittest.main()
