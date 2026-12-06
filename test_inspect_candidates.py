import contextlib, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from inspect_candidates import inspect, run, text_fields

class InspectTest(unittest.TestCase):
    def test_nested_content_excludes_roles_and_urls(self):
        self.assertEqual(text_fields({'role':'user','messages':[{'content':'hello'}],'url':'https://test'}),['hello'])
    def test_schema_summary_does_not_store_content(self):
        message='Türkçe içerik '+('örnek '*15)+' test@example.org'
        responses=[{'splits':[{'config':'default','split':'train'}]}, {'features':[{'name':'text'}], 'rows':[{'row':{'text':message}}]}]
        with patch('inspect_candidates.fetch',side_effect=responses): r=inspect({'id':'a/b','revision':'abc','licenses':'cc-by-4.0'})
        self.assertEqual(r['fields'],['text']);self.assertEqual(r['privacy_pattern_hits'],1);self.assertNotIn(message,str(r));self.assertEqual(r['status'],'not_approved')
        self.assertEqual(r['config_selection'],'first_train_unverified_language')

    def test_explicit_turkish_config_is_preferred(self):
        responses=[{'splits':[{'config':'20231201.ab','split':'train'}, {'config':'20231201.tr','split':'train'}]},
                   {'features':[], 'rows':[]}]
        with patch('inspect_candidates.fetch',side_effect=responses) as fetch:
            result=inspect({'id':'wikimedia/wikisource','revision':'abc','licenses':'test'})
        self.assertEqual(result['config'],'20231201.tr')
        self.assertEqual(result['config_selection'],'explicit_turkish_config')
        self.assertIn('config=20231201.tr',fetch.call_args_list[1].args[0])

    def test_old_results_do_not_skip_corrected_scan(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); old=root/'icerik-onizleme.jsonl'
            old.write_text(json.dumps({'id':'a/b'})+'\n')
            source=root/'candidates.jsonl'
            source.write_text(json.dumps({'id':'a/b','revision':'abc','licenses':'x','status':'candidate','score':1})+'\n')
            responses=[{'splits':[{'config':'tr','split':'train'}]}, {'features':[], 'rows':[]}]
            with patch('inspect_candidates.DATA',root), patch('inspect_candidates.fetch',side_effect=responses), contextlib.redirect_stdout(io.StringIO()):
                run(source,1)
            result=json.loads((root/'icerik-onizleme-v2.jsonl').read_text())
            self.assertEqual(result['config_selection'],'explicit_turkish_config')
            self.assertEqual(json.loads(old.read_text())['id'],'a/b')

if __name__=='__main__': unittest.main()
