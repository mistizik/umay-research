import json, tempfile, unittest
from pathlib import Path
from probe_tokenizers import load_probes

class ProbeTest(unittest.TestCase):
    def test_valid_and_duplicate_rows(self):
        row={'id':'1','text':'Türkçe','kind':'standard','language':'tr'}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path=Path(tmp)/'probe.jsonl';path.write_text(json.dumps(row)+'\n',encoding='utf8')
            self.assertEqual(load_probes(path),[row])
            path.write_text((json.dumps(row)+'\n')*2,encoding='utf8')
            with self.assertRaises(ValueError):load_probes(path)

if __name__=='__main__':unittest.main()
