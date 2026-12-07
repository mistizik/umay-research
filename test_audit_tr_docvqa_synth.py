import csv, json, tempfile, unittest
from pathlib import Path
from audit_tr_docvqa_synth import audit, answer_matches_source, offer_discount_delta_cents


class TRDocVQASynthAuditTest(unittest.TestCase):
    def test_offer_discount_rounding_delta_is_reported_in_cents(self):
        item={'quantity':1,'unit_price':100,'discount_rate':10,'discount_amount':9.99}
        self.assertEqual(offer_discount_delta_cents(item),1)

    def test_source_answers_normalize_turkish_money_and_dates(self):
        self.assertTrue(answer_matches_source(1091897.32,'₺1.091.897,32'))
        self.assertTrue(answer_matches_source('2025-12-14','14.12.2025'))
        self.assertFalse(answer_matches_source(1091897.32,'₺1.091.897,31'))

    def test_checks_document_question_source_and_manifest_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('documents','annotations','source_records','manifests'):
                (root/folder).mkdir()
            docs={'document_id':'invoice_1','document_type':'invoice','image_path':'images/invoice_1.png','split':'train','num_questions':1}
            source={'document_id':'invoice_1','seller':{'name':'ACME'},'items':[],'subtotal':0,'vat_total':0,'grand_total':0,'payable_amount':0}
            qa={'question_id':'invoice_1_q1','document_id':'invoice_1','document_type':'invoice','image_path':'images/invoice_1.png','question':'Satıcı kim?','answer':'ACME','field':'seller.name','split':'train'}
            (root/'documents/train_documents.jsonl').write_text(json.dumps(docs)+'\n')
            for split in ('val','test'):
                (root/f'documents/{split}_documents.jsonl').write_text('')
            (root/'source_records/invoices.jsonl').write_text(json.dumps(source)+'\n')
            for typ in ('contracts','offers'):
                (root/f'source_records/{typ}.jsonl').write_text('')
            (root/'annotations/train.jsonl').write_text(json.dumps(qa)+'\n')
            for split in ('val','test'):
                (root/f'annotations/{split}.jsonl').write_text('')
            with (root/'manifests/all_manifest.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=('document_id','split','document_type','image_path'))
                writer.writeheader(); writer.writerow({k:docs[k] for k in writer.fieldnames})
            report=audit(root)
            self.assertTrue(report['passed_structural_checks'])
            self.assertEqual(report['question_count'],1)
            self.assertEqual(report['question_template_counts_by_split'],{'train':1,'val':0,'test':0})
            self.assertEqual(report['structural_errors'],{})

    def test_detects_missing_source_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('documents','annotations','source_records','manifests'):
                (root/folder).mkdir()
            docs={'document_id':'invoice_1','document_type':'invoice','image_path':'images/invoice_1.png','split':'train','num_questions':1}
            qa={'question_id':'invoice_1_q1','document_id':'invoice_1','document_type':'invoice','image_path':'images/invoice_1.png','question':'Satıcı kim?','answer':'ACME','field':'seller.name','split':'train'}
            (root/'documents/train_documents.jsonl').write_text(json.dumps(docs)+'\n')
            for split in ('val','test'):
                (root/f'documents/{split}_documents.jsonl').write_text('')
            source={'document_id':'invoice_1','seller':{},'items':[],'subtotal':0,'vat_total':0,'grand_total':0,'payable_amount':0}
            (root/'source_records/invoices.jsonl').write_text(json.dumps(source)+'\n')
            for typ in ('contracts','offers'):
                (root/f'source_records/{typ}.jsonl').write_text('')
            (root/'annotations/train.jsonl').write_text(json.dumps(qa)+'\n')
            for split in ('val','test'):
                (root/f'annotations/{split}.jsonl').write_text('')
            with (root/'manifests/all_manifest.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=('document_id','split','document_type','image_path'))
                writer.writeheader(); writer.writerow({k:docs[k] for k in writer.fieldnames})
            report=audit(root)
            self.assertFalse(report['passed_structural_checks'])
            self.assertEqual(report['structural_errors']['annotation_field_missing_from_source_record'],1)

    def test_reports_question_templates_shared_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('documents','annotations','source_records','manifests'):
                (root/folder).mkdir()
            manifest=[]; sources=[]
            for split in ('train','val','test'):
                doc_id=f'invoice_{split}'
                doc={'document_id':doc_id,'document_type':'invoice','image_path':f'images/{doc_id}.png','split':split,'num_questions':1}
                qa={'question_id':f'{doc_id}_q1','document_id':doc_id,'document_type':'invoice','image_path':doc['image_path'],'question':'Satıcı kim?','answer':'ACME','field':'seller.name','split':split}
                (root/f'documents/{split}_documents.jsonl').write_text(json.dumps(doc)+'\n')
                (root/f'annotations/{split}.jsonl').write_text(json.dumps(qa)+'\n')
                sources.append({'document_id':doc_id,'seller':{'name':'ACME'},'items':[],'subtotal':0,'vat_total':0,'grand_total':0,'payable_amount':0})
                manifest.append({k:doc[k] for k in ('document_id','split','document_type','image_path')})
            (root/'source_records/invoices.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in sources))
            for kind in ('contracts','offers'):
                (root/f'source_records/{kind}.jsonl').write_text('')
            with (root/'manifests/all_manifest.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=('document_id','split','document_type','image_path'))
                writer.writeheader(); writer.writerows(manifest)
            report=audit(root)
            self.assertTrue(report['passed_source_value_checks'])
            self.assertEqual(report['shared_question_field_template_counts'],{'train_val':1,'train_test':1,'val_test':1})


if __name__ == '__main__': unittest.main()
