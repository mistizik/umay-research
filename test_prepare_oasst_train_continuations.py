import unittest

from prepare_oasst_train_continuations import continuation
from prepare_umay10_chat_sft_candidate import normalize_messages


class ContinuationTests(unittest.TestCase):
    def test_extends_the_selected_branch_and_rejects_unreviewed_followup(self):
        def node(role, text, children=()):
            return {"role": role, "text": text, "lang": "en", "message_id": role,
                    "rank": 0, "deleted": False, "review_result": True, "replies": list(children)}

        last = node("assistant", "Thursday.")
        followup = node("prompter", "Which day?", [last])
        first = node("assistant", "Please choose a day.", [followup])
        root = node("prompter", "Can we set a meeting?", [first])
        original = {"case_id": "fixture", "messages": normalize_messages([
            {"role": "user", "content": root["text"]}, {"role": "assistant", "content": first["text"]},
        ], "en")}
        record = continuation({"prompt": root}, original)
        self.assertEqual(record["case_id"], original["case_id"])
        self.assertEqual(record["messages"][:3], original["messages"])
        self.assertEqual(record["messages"][-1]["content"], last["text"])
        last["review_result"] = False
        self.assertIsNone(continuation({"prompt": root}, original))
