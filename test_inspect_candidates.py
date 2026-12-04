import unittest
from unittest.mock import patch
from inspect_candidates import inspect, text_fields

class InspectTest(unittest.TestCase):
    def test_nested_content_excludes_roles_and_urls(self):
        self.assertEqual(text_fields({'role':'user','messages':[{'content':'hello'}],'url':'https://test'}),['hello'])
    def test_schema_summary_does_not_store_content(self):
        message='Türkçe içerik '+('örnek '*15)+' test@example.org'
        responses=[{'splits':[{'config':'default','split':'train'}]}, {'features':[{'name':'text'}], 'rows':[{'row':{'text':message}}]}]
        with patch('inspect_candidates.fetch',side_effect=responses): r=inspect({'id':'a/b','revision':'abc','licenses':'cc-by-4.0'})
        self.assertEqual(r['fields'],['text']);self.assertEqual(r['email_or_tr_phone_hits'],1);self.assertNotIn(message,str(r));self.assertEqual(r['status'],'not_approved')

if __name__=='__main__': unittest.main()
