import contextlib, hashlib, io, json, tempfile, time, unittest, urllib.parse
from pathlib import Path
from unittest.mock import patch
import corpus
import verify_corpus
from collections import namedtuple

shutil_usage = namedtuple("usage", "total used free")

class CorpusTest(unittest.TestCase):
    def test_quota_and_free_space_prevent_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); target=root/'data'; target.write_text('12345')
            with self.assertRaises(RuntimeError): corpus.guarded_write(target,'6789',root,limit=8,min_free=0)
            self.assertEqual(target.read_text(),'12345')
            corpus.guarded_write(target,'67',root,limit=8,min_free=0)
            self.assertEqual(target.read_text(),'1234567')
            with patch.object(corpus.shutil,'disk_usage',return_value=shutil_usage(100,90,10)):
                with self.assertRaises(RuntimeError): corpus.guarded_write(target,'xx',root,limit=100,min_free=9)
            self.assertEqual(target.read_text(),'1234567')
    def test_clean_fingerprint_and_split(self):
        self.assertEqual(corpus.clean('short'),'')
        self.assertEqual(corpus.page_offsets(525,10)[0],0)
        self.assertEqual(corpus.page_offsets(525,10)[-1],475)
        self.assertEqual(len(set(corpus.page_offsets(525,10))),10)
        long_text=''.join(chr(65 + i % 26) for i in range(2000))
        crop, offset = corpus.clean_with_offset(long_text)
        self.assertEqual(crop,long_text[offset:offset+corpus.MAX_TEXT])
        self.assertEqual(corpus.privacy_flag('email: sample@example.org'), 'email')
        self.assertEqual(corpus.privacy_flags('email: sample@example.org, VKN: 1234567890'), ('email', 'tax_id_label'))
        self.assertEqual(corpus.privacy_flag('tel: 0532 123 45 67'), 'tr_mobile')
        self.assertEqual(corpus.privacy_flag('T.C. Kimlik No: 12345678901'), 'tr_identity_label')
        self.assertEqual(corpus.privacy_flag('VKN: 1234567890'), 'tax_id_label')
        self.assertIsNone(corpus.privacy_flag('VKN: açıklanmadı'))
        self.assertIsNone(corpus.privacy_flag('Güzel bir gün.'))
        started = time.perf_counter()
        self.assertEqual(corpus.privacy_flags('a' * 100_000), ())
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(corpus.fingerprint('Bir  TEST'),corpus.fingerprint('bir test'))
        self.assertEqual(corpus.split_key('same-doc'),corpus.split_key('same-doc'))
        self.assertEqual(corpus.simhash('bir iki üç dört beş altı yedi sekiz'),corpus.simhash('bir iki üç dört beş altı yedi sekiz'))
    def test_page_cache_reuses_download(self):
        spec={'id':'org/source','config':'tr'}
        response={'rows':[{'row_idx':0,'row':{'id':'1','text':'hello','image':'not retained'}}]}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            with patch.object(corpus,'DATA',Path(tmp)),patch.object(corpus,'fetch',return_value=response) as fetch:
                first=corpus.cached_page(spec,'train',0,'sha1')
                second=corpus.cached_page(spec,'train',0,'sha1')
                self.assertEqual(first,second); self.assertEqual(fetch.call_count,1)
                self.assertNotIn('image',first['rows'][0]['row'])
    def test_shingles_detect_near_duplicate_not_unrelated_or_short_text(self):
        original = ' '.join(f'kelime{i}' for i in range(50))
        shingles = corpus.word_shingles(original)
        index = {s:[0] for s in shingles}
        self.assertTrue(corpus.near_shingle_match(corpus.word_shingles(original + ' yeni'), index, [shingles]))
        extended=corpus.word_shingles(original + ' ' + ' '.join(f'ek{i}' for i in range(15)))
        self.assertLess(len(extended & shingles)/len(extended | shingles), .8)
        self.assertTrue(corpus.near_shingle_match(extended, index, [shingles]))
        self.assertFalse(corpus.near_shingle_match(corpus.word_shingles(' '.join(f'baska{i}' for i in range(50))), index, [shingles]))
        self.assertFalse(corpus.near_shingle_match(corpus.word_shingles('bir iki üç dört beş'), index, [shingles]))
    def test_rate_limit_waits_and_retries(self):
        import urllib.error
        from email.message import Message
        headers=Message(); headers['Retry-After']='11'
        err=urllib.error.HTTPError('https://example.org',429,'limit',headers,None)
        with patch.object(corpus.urllib.request,'urlopen',side_effect=[err,io.BytesIO(b'{"ok":true}')]), patch.object(corpus.time,'sleep') as sleep, contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(corpus.fetch('https://example.org')['ok']); sleep.assert_called_once_with(11)
    def test_incomplete_source_never_releases_corpus(self):
        spec={'id':'bad/source','config':'tr','lang':'tr','kind':'encyclopedia','license':'test'}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp)
            with patch.object(corpus,'DATA',root),patch.object(corpus,'SOURCES',[spec]),patch.object(corpus,'revision',side_effect=OSError('offline')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit): corpus.make_run(1)
            run=next(root.glob('corpus-*'))
            self.assertEqual(json.loads((run/'manifest.json').read_text())['status'],'incomplete')
            self.assertFalse((run/'train.jsonl').exists())
    def test_end_to_end_split_and_provenance(self):
        specs=[{'id':'wiki','config':'tr','lang':'tr','kind':'encyclopedia','license':'test'}, {'id':'wiki','config':'en','lang':'en','kind':'encyclopedia','license':'test'}, {'id':'docs','config':'default','lang':'tr','kind':'synthetic_documents','license':'test'}, {'id':'chat','config':'default','lang':'tr','kind':'synthetic_dialogue','license':'test','source_splits':True}]
        def fake_fetch(url):
            query=urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            if '/size?' in url:
                ds=query['dataset'][0]
                configs={'wiki':['tr','en'],'docs':['default'],'chat':['default']}[ds]
                sections=['train','validation','test'] if ds=='chat' else ['train']
                return {'size':{'splits':[{'config':c,'split':s,'num_rows':300} for c in configs for s in sections]}}
            config=query['config'][0]; ds=query['dataset'][0]; section=query['split'][0]
            rows=[]
            for i in range(300):
                bits=[hashlib.sha256(f'{ds}-{config}-{section}-{i}-{j}'.encode()).hexdigest()[:12] for j in range(30)]
                text=' '.join(bits)
                row={'id':section+str(i),'text':text}
                if ds=='chat': row['messages']=[{'content':text}]
                rows.append({'row_idx':i,'row':row})
            return {'rows':rows}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp)
            with patch.object(corpus,'DATA',root),patch.object(corpus,'SOURCES',specs),patch.object(corpus,'fetch',side_effect=fake_fetch),patch.object(corpus,'revision',return_value='abc'),contextlib.redirect_stdout(io.StringIO()):
                run=corpus.make_run(1)
            manifest=json.loads((run/'manifest.json').read_text()); self.assertEqual(manifest['status'],'complete')
            self.assertEqual(set(verify_corpus.verify(run)), {'train','validation','test'})
            seen=set()
            for split in ('train','validation','test'):
                rows=[json.loads(x) for x in (run/f'{split}.jsonl').read_text().splitlines()]
                self.assertEqual({r['language'] for r in rows},{'tr','en'})
                self.assertEqual({r['kind'] for r in rows},{'encyclopedia','synthetic_documents','synthetic_dialogue'})
                for row in rows:
                    self.assertEqual(row['split'],split); self.assertNotIn(row['sha256_normalized'],seen); seen.add(row['sha256_normalized'])
            with patch.object(corpus,'DATA',root/'mixed'),patch.object(corpus,'SOURCES',specs),patch.object(corpus,'fetch',side_effect=fake_fetch),patch.object(corpus,'revision',return_value='abc'),contextlib.redirect_stdout(io.StringIO()):
                mixed=corpus.make_run(1, 'wiki50')
            self.assertEqual(json.loads((mixed/'manifest.json').read_text())['source_mix'],'wiki50')
            verify_corpus.verify(mixed)
            manifest_path=run/'manifest.json'; original_manifest=json.loads(manifest_path.read_text())
            original_manifest['files_sha256'].pop('test.jsonl'); manifest_path.write_text(json.dumps(original_manifest))
            with self.assertRaisesRegex(ValueError,'missing file hash in manifest: test.jsonl'): verify_corpus.verify(run)
            original_manifest['files_sha256']['test.jsonl']=hashlib.sha256((run/'test.jsonl').read_bytes()).hexdigest(); manifest_path.write_text(json.dumps(original_manifest))
            rows=[json.loads(x) for x in (mixed/'train.jsonl').read_text().splitlines()]
            tr=[r for r in rows if r['language']=='tr']
            wiki_bytes=sum(len(r['text'].encode()) for r in tr if r['kind']=='encyclopedia')
            self.assertAlmostEqual(wiki_bytes/sum(len(r['text'].encode()) for r in tr), .5, delta=.03)
            train=run/'train.jsonl'; train.write_text(train.read_text() + train.read_text().splitlines()[0]+'\n')
            with self.assertRaisesRegex(ValueError,'file hash mismatch: train.jsonl'): verify_corpus.verify(run)

if __name__ == '__main__': unittest.main()
