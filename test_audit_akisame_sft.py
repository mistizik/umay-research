import unittest

from audit_akisame_sft import summarize_rows


class AkisameSftAuditTests(unittest.TestCase):
    def test_counts_plain_chat_and_excludes_hidden_or_tool_rows(self):
        rows = [
            {"source": "chat", "conversations": [
                {"role": "user", "content": "Merhaba"},
                {"role": "assistant", "content": "Merhaba!"},
            ]},
            {"source": "chat", "conversations": [
                {"role": "system", "content": "Follow this prompt"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "<think>hmm</think>Hello"},
            ]},
            {"source": "chat", "conversations": [
                {"role": "user", "content": "Tool?"},
                {"role": "assistant", "tool_calls": [{"name": "lookup"}]},
                {"role": "tool", "content": "result"},
            ]},
        ]
        summary = summarize_rows(rows)
        metrics = summary["source_counts"]["chat"]
        self.assertEqual(summary["rows"], 3)
        self.assertEqual(summary["exact_duplicate_dialogue_rows"], 0)
        self.assertEqual(metrics["plain_chat_rows_no_system_tool_or_think"], 1)
        self.assertEqual(metrics["rows_with_system"], 1)
        self.assertEqual(metrics["rows_with_tool_activity"], 1)
        self.assertEqual(metrics["rows_with_think_marker"], 1)

    def test_exact_duplicate_dialogue_is_reported(self):
        row = {"source": "chat", "conversations": [
            {"role": "user", "content": "selam"},
            {"role": "assistant", "content": "merhaba"},
        ]}
        summary = summarize_rows([row, row])
        self.assertEqual(summary["exact_duplicate_dialogue_rows"], 1)


if __name__ == "__main__":
    unittest.main()
