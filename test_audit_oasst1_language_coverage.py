import unittest

from audit_oasst1_language_coverage import summarize


class Oasst1LanguageCoverageTests(unittest.TestCase):
    def test_counts_messages_and_distinct_conversation_trees_by_language(self):
        messages = [
            {"lang": "tr", "role": "prompter", "message_tree_id": "tr-1", "review_result": True, "deleted": False},
            {"lang": "tr", "role": "assistant", "message_tree_id": "tr-1", "review_result": True, "deleted": False},
            {"lang": "en", "role": "assistant", "message_tree_id": "en-1", "review_result": False, "deleted": False},
        ]
        result = summarize(messages, [{"prompt": {"lang": "tr"}}, {"prompt": {"lang": "en"}}])
        self.assertEqual(result["messages_by_language"], {"en": 1, "tr": 2})
        self.assertEqual(result["unique_message_tree_ids_by_language"], {"en": 1, "tr": 1})
        self.assertEqual(result["messages_by_language_and_role"]["tr/prompter"], 1)
        self.assertEqual(result["tree_prompt_languages"], {"en": 1, "tr": 1})


if __name__ == "__main__":
    unittest.main()
