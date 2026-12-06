import contextlib, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from inspect_candidates import fetch, inspect, run, text_fields

class InspectTest(unittest.TestCase):
    def test_rate_limit_is_not_retried_inside_fetch(self):
        import urllib.error
        from email.message import Message
        headers=Message();headers['Retry-After']='2'
        error=urllib.error.HTTPError('https://example.org',429,'limit',headers,None)
        with patch('inspect_candidates.urllib.request.urlopen',side_effect=error) as request, patch('inspect_candidates.time.sleep') as sleep:
            with self.assertRaises(urllib.error.HTTPError): fetch('https://example.org')
            self.assertEqual(request.call_count,1);sleep.assert_not_called()

    def test_rate_limit_stops_queued_previews(self):
        import urllib.error
        from email.message import Message
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); source=root/'candidates.jsonl'
            rows=[{'id':f'org/{i:02}','revision':'abc','licenses':'x','status':'candidate','score':1} for i in range(20)]
            source.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            def fail(row):
                headers=Message();headers['Retry-After']='66'
                raise urllib.error.HTTPError('https://example.org',429,'limit',headers,None)
            with patch('inspect_candidates.DATA',root), patch('inspect_candidates.inspect',side_effect=fail) as mock, contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(run(source,20))
            self.assertLessEqual(mock.call_count,2)
            records=[json.loads(line) for line in (root/'icerik-onizleme-v3.jsonl').read_text().splitlines()]
            self.assertEqual(records[0]['http_status'],429)
            self.assertEqual(records[0]['retry_after'],'66');self.assertIn('observed_utc',records[0])

    def test_temporary_server_error_retries(self):
        import urllib.error
        error=urllib.error.HTTPError('https://example.org',500,'server',None,None)
        with patch('inspect_candidates.urllib.request.urlopen',side_effect=[error,io.BytesIO(b'{"ok":true}')]), patch('inspect_candidates.time.sleep') as sleep:
            self.assertTrue(fetch('https://example.org')['ok']);sleep.assert_called_once_with(1)

    def test_nested_content_excludes_roles_and_urls(self):
        self.assertEqual(text_fields({'role':'user','messages':[{'content':'hello'}],'url':'https://test'}),['hello'])
    def test_schema_summary_does_not_store_content(self):
        message='Türkçe içerik '+('örnek '*15)+' test@example.org'
        responses=[{'sha':'new'}, {'splits':[{'config':'default','split':'train'}]}, {'features':[{'name':'text'}], 'rows':[{'row':{'text':message}}]}, {'sha':'new'}]
        with patch('inspect_candidates.fetch',side_effect=responses): r=inspect({'id':'a/b','revision':'abc','licenses':'cc-by-4.0'})
        self.assertEqual(r['fields'],['text']);self.assertEqual(r['privacy_pattern_hits'],1);self.assertNotIn(message,str(r));self.assertEqual(r['status'],'not_approved')
        self.assertEqual(r['config_selection'],'first_train_unverified_language')
        self.assertEqual(r['inventory_revision'],'abc');self.assertEqual(r['hub_sha_before'],'new');self.assertFalse(r['viewer_revision_pinned'])

    def test_explicit_turkish_config_is_preferred(self):
        responses=[{'sha':'new'}, {'splits':[{'config':'20231201.ab','split':'train'}, {'config':'20231201.tr','split':'train'}]},
                   {'features':[], 'rows':[]}, {'sha':'new'}]
        with patch('inspect_candidates.fetch',side_effect=responses) as fetch:
            result=inspect({'id':'wikimedia/wikisource','revision':'abc','licenses':'test'})
        self.assertEqual(result['config'],'20231201.tr')
        self.assertEqual(result['config_selection'],'explicit_turkish_config')
        self.assertIn('config=20231201.tr',fetch.call_args_list[2].args[0])

    def test_revision_change_rejects_preview(self):
        responses=[{'sha':'old'}, {'splits':[{'config':'tr','split':'train'}]}, {'features':[], 'rows':[]}, {'sha':'new'}]
        with patch('inspect_candidates.fetch',side_effect=responses):
            with self.assertRaisesRegex(RuntimeError,'revision changed'):
                inspect({'id':'a/b','revision':'old','licenses':'x'})

    def test_old_results_do_not_skip_corrected_scan(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); old=root/'icerik-onizleme.jsonl'
            old.write_text(json.dumps({'id':'a/b'})+'\n')
            source=root/'candidates.jsonl'
            source.write_text(json.dumps({'id':'a/b','revision':'abc','licenses':'x','status':'candidate','score':1})+'\n')
            responses=[{'sha':'new'}, {'splits':[{'config':'tr','split':'train'}]}, {'features':[], 'rows':[]}, {'sha':'new'}]
            with patch('inspect_candidates.DATA',root), patch('inspect_candidates.fetch',side_effect=responses), contextlib.redirect_stdout(io.StringIO()):
                run(source,1)
            result=json.loads((root/'icerik-onizleme-v3.jsonl').read_text())
            self.assertEqual(result['config_selection'],'explicit_turkish_config')
            self.assertEqual(json.loads(old.read_text())['id'],'a/b')

    def test_failed_preview_retries_and_success_is_reused(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); source=root/'candidates.jsonl'
            source.write_text(json.dumps({'id':'a/b','revision':'abc','licenses':'x','status':'candidate','score':1})+'\n')
            success={'id':'a/b','status':'not_approved','sampled_rows':1}
            with patch('inspect_candidates.DATA',root), patch('inspect_candidates.inspect',side_effect=[OSError('offline'),success]) as mock, contextlib.redirect_stdout(io.StringIO()):
                run(source,1); run(source,1); run(source,1)
            rows=[json.loads(line) for line in (root/'icerik-onizleme-v3.jsonl').read_text().splitlines()]
            self.assertEqual(mock.call_count,2);self.assertIn('error',rows[0]);self.assertNotIn('error',rows[1])
            self.assertEqual(rows[0]['audit_sha256'],rows[1]['audit_sha256'])

    def test_changed_audit_is_rescanned(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); source=root/'candidates.jsonl'
            row={'id':'a/b','revision':'abc','licenses':'x','status':'candidate','score':1}
            source.write_text(json.dumps(row)+'\n')
            with patch('inspect_candidates.DATA',root), patch('inspect_candidates.inspect',return_value={'id':'a/b','status':'not_approved','sampled_rows':1}) as mock, contextlib.redirect_stdout(io.StringIO()):
                run(source,1)
                row['score']=2;source.write_text(json.dumps(row)+'\n');run(source,1)
            rows=[json.loads(line) for line in (root/'icerik-onizleme-v3.jsonl').read_text().splitlines()]
            self.assertEqual(mock.call_count,2);self.assertNotEqual(rows[0]['audit_sha256'],rows[1]['audit_sha256'])

    def test_skip_errors_continues_with_unattempted_candidates(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp);source=root/'candidates.jsonl'
            rows=[{'id':f'org/{i}','revision':'abc','licenses':'x','status':'candidate','score':1} for i in range(2)]
            source.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            success={'id':'org/1','status':'not_approved','sampled_rows':1}
            with patch('inspect_candidates.DATA',root), patch('inspect_candidates.inspect',side_effect=[OSError('offline'),success]) as mock, contextlib.redirect_stdout(io.StringIO()):
                run(source,1);run(source,2,retry_errors=False)
            saved=[json.loads(line) for line in (root/'icerik-onizleme-v3.jsonl').read_text().splitlines()]
            self.assertEqual(mock.call_count,2);self.assertIn('error',saved[0]);self.assertEqual(saved[1]['id'],'org/1')

if __name__=='__main__': unittest.main()
