import unittest

from prepare_tr_docvqa_template_holdout import build_splits, select_template_holdout, template_key


class TemplateHoldoutTest(unittest.TestCase):
    def setUp(self):
        self.train_docs, self.val_docs = [], []
        self.train_annotations, self.val_annotations = [], []
        self.train_records, self.val_records = {}, {}
        for split, docs, annotations, records in (
            ("train", self.train_docs, self.train_annotations, self.train_records),
            ("val", self.val_docs, self.val_annotations, self.val_records),
        ):
            for kind in ("invoice", "contract", "offer"):
                for number in range(4):
                    doc_id = f"{split}_{kind}_{number}"
                    record = {"document_id": doc_id, "number": str(number), "name": f"{kind} {number}"}
                    docs.append({"document_id": doc_id, "document_type": kind})
                    records[doc_id] = record
                    for template in range(4):
                        field = "number" if template % 2 == 0 else "name"
                        question = f"{kind} question family {template}?"
                        value = record[field]
                        annotations.append({"document_id": doc_id, "document_type": kind,
                                            "question_id": f"{doc_id}_q{template}", "field": field,
                                            "question": question, "answer": value})

    def test_holdout_is_repeatable_and_has_each_document_type(self):
        first, types = select_template_holdout(self.train_annotations, seed=43, fraction=0.25)
        again, _ = select_template_holdout(self.train_annotations, seed=43, fraction=0.25)
        self.assertEqual(first, again)
        self.assertTrue(all(any(kind in types[key] for key in first)
                            for kind in ("invoice", "contract", "offer")))

    def test_build_splits_have_disjoint_templates_and_documents(self):
        train, evaluation, manifest = build_splits(
            self.train_docs, self.train_annotations, self.train_records,
            self.val_docs, self.val_annotations, self.val_records,
            train_document_limit=9, eval_document_limit=9,
            qa_per_document=2, seed=43, template_fraction=0.25,
        )
        templates_by_id = {
            row["question_id"]: template_key(row)
            for row in (*self.train_annotations, *self.val_annotations)
        }
        train_templates = {templates_by_id[row["case_id"]] for row in train}
        eval_templates = {templates_by_id[row["case_id"]] for row in evaluation}
        self.assertTrue(train)
        self.assertTrue(evaluation)
        self.assertFalse(train_templates & eval_templates)
        self.assertEqual(manifest["template_overlap"], 0)
        self.assertEqual(manifest["document_id_overlap"], 0)
        self.assertEqual(set(manifest["validation_type_counts"]), {"contract", "invoice", "offer"})


if __name__ == "__main__":
    unittest.main()
