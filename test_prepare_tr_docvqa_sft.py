import unittest

from prepare_tr_docvqa_sft import make_example, select_balanced_documents
from score_tr_docvqa_sft import answer_matches, score


class PrepareTRDocVQASFTTest(unittest.TestCase):
    def test_document_selection_is_repeatable_and_balanced(self):
        documents = ([{"document_id": f"{kind}_{i}", "document_type": kind}
                      for kind in ("invoice", "contract", "offer") for i in range(5)])
        first = select_balanced_documents(documents, 8, 43)
        self.assertEqual(first, select_balanced_documents(documents, 8, 43))
        counts = {kind: sum(row["document_type"] == kind for row in first)
                  for kind in ("invoice", "contract", "offer")}
        self.assertEqual(sorted(counts.values()), [2, 3, 3])

    def test_example_preserves_answer_and_marks_structured_input(self):
        annotation = {"document_id": "invoice_1", "document_type": "invoice",
                      "question_id": "q1", "field": "seller.name",
                      "question": "Satıcı kim?", "answer": "Örnek Ltd."}
        record = {"document_id": "invoice_1", "seller": {"name": "Örnek Ltd."}}
        example = make_example(annotation, record)
        user, assistant = example["messages"]
        self.assertIn("JSON", user["content"])
        self.assertIn("Satıcı kim?", user["content"])
        self.assertEqual(assistant["content"], "Örnek Ltd.")

    def test_structured_qa_scoring_normalizes_dates_and_amounts_without_number_ids(self):
        self.assertTrue(answer_matches("1.234,50 TL", "1234.50", "payable_amount"))
        self.assertTrue(answer_matches("14.12.2025", "2025-12-14", "invoice_date"))
        self.assertFalse(answer_matches("00123", "123", "invoice_no"))

    def test_scoring_reports_per_task_group_and_missing_predictions(self):
        examples = [{"case_id": "a", "document_type": "invoice", "field": "payable_amount",
                     "messages": [{"role": "user", "content": "soru"},
                                  {"role": "assistant", "content": "1.234,50 TL"}]},
                    {"case_id": "b", "document_type": "contract", "field": "contract_no",
                     "messages": [{"role": "user", "content": "soru"},
                                  {"role": "assistant", "content": "00123"}]}]
        result = score(examples, [{"case_id": "a", "output": "1234.50"},
                                  {"case_id": "b", "output": "123"}])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["by_document_type"]["invoice"]["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
