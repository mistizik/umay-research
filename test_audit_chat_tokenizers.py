import unittest

from audit_chat_tokenizers import measure


class ChatTokenizerAuditTests(unittest.TestCase):
    def test_counts_bytes_unknowns_and_decode_errors_by_language_and_role(self):
        turns = [("tr", "user", "ış"), ("en", "assistant", "ok")]
        result = measure(turns, lambda text: [0] if text == "ış" else [1, 2],
                         lambda ids: "ok" if ids == [1, 2] else "?", 0)
        self.assertEqual(result["tr/user"], {
            "turns": 1, "utf8_bytes": 4, "tokens": 1, "unknown_tokens": 1, "roundtrip_failures": 1,
        })
        self.assertEqual(result["en/assistant"]["roundtrip_failures"], 0)
