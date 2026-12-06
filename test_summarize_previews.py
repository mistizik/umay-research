import unittest
from summarize_previews import summarize


class PreviewSummaryTest(unittest.TestCase):
    def test_latest_attempt_and_snapshot_are_counted_without_identifiers(self):
        audit=[{'id':'org/a','status':'candidate'},{'id':'org/b','status':'candidate'},{'id':'org/c','status':'hold'}]
        attempts=[{'id':'org/a','audit_sha256':'old','error':'HTTP Error 500'},
                  {'id':'org/a','audit_sha256':'new','error':'HTTP Error 500'},
                  {'id':'org/a','audit_sha256':'new','sampled_rows':10,'config_selection':'first_train_unverified_language',
                   'inventory_revision':'a','hub_sha_before':'b','text_fields_40plus':1,'privacy_pattern_hits':1,
                   'fields':['text','instruction','question']},
                  {'id':'org/b','audit_sha256':'new','error':'No visible train split'}]
        r=summarize(audit,attempts,'new')
        self.assertEqual(r['counts']['previewed'],2);self.assertEqual(r['counts']['attempt_records'],3)
        self.assertEqual(r['counts']['successful_previews'],1);self.assertEqual(r['counts']['inventory_revision_differs'],1)
        self.assertEqual(r['schema_field_signals_overlap']['text_or_content_field'],1)
        self.assertEqual(r['schema_field_signals_overlap']['instruction_field'],1)
        self.assertEqual(r['error_categories'],{'no_visible_train_split':1});self.assertNotIn('org/a',str(r))
        with self.assertRaises(ValueError): summarize(audit,[{'id':'org/c','audit_sha256':'new'}],'new')
