import contextlib, csv, io, json, tempfile, unittest, urllib.error
from pathlib import Path
from unittest.mock import patch
import sample_sources

class SampleTest(unittest.TestCase):
    def test_422_falls_back_to_preview_and_keeps_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'data').mkdir()
            with (root/'data/envanter.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['id','revision','licenses']); w.writeheader(); w.writerow({'id':'a/b','revision':'abc','licenses':'cc-by-4.0'})
            payload={'rows':[{'row_idx':4,'row':{'text':'Merhaba dünya','url':'https://example.org'}}]}
            response=io.BytesIO(json.dumps(payload).encode())
            error=urllib.error.HTTPError('https://example.org',422,'large',None,None)
            with patch.object(sample_sources,'ROOT',root), patch.object(sample_sources,'SOURCES',[('a/b','default')]), patch.object(sample_sources.urllib.request,'urlopen',side_effect=[error,response]), contextlib.redirect_stdout(io.StringIO()):
                sample_sources.sample()
            files=list((root/'data').glob('kaynak-ornekleri-*.jsonl')); self.assertEqual(len(files),1)
            row=json.loads(files[0].read_text()); self.assertEqual(row['text'],'Merhaba dünya'); self.assertEqual(row['row_idx'],4); self.assertEqual(row['inventory_revision_unverified'],'abc')

if __name__ == '__main__': unittest.main()
