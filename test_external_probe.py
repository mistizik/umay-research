import json, tempfile, unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from external_probe import index_text, overlaps, main


class ExternalProbeTest(unittest.TestCase):
    def test_detects_overlap_and_excludes_short_unassessable_text(self):
        text=' '.join(f'kelime{i}' for i in range(50))
        index, shingles, hashes=defaultdict(list), [], set()
        index_text(text,index,shingles,hashes)
        self.assertTrue(overlaps(text,index,shingles,hashes))
        self.assertTrue(overlaps(text+' başka',index,shingles,hashes))
        self.assertTrue(overlaps('kısa metin',index,shingles,hashes))
        self.assertFalse(overlaps(' '.join(f'farklı{i}' for i in range(50)),index,shingles,hashes))

    def test_incomplete_page_never_releases_probe(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp); corpus=root/'corpus'; corpus.mkdir()
            for split in ('train','validation'):
                (corpus/f'{split}.jsonl').write_text(json.dumps({'text':'uzun kaynak metni'})+'\n')
            size={'size':{'splits':[{'config':'20231201.tr','split':'train','num_rows':50}]}}
            with patch('external_probe.DATA',root), patch('external_probe.verify'), patch('external_probe.revision',return_value='abc'), \
                 patch('external_probe.fetch',return_value=size), patch('external_probe.cached_page',return_value={'rows':[]}), \
                 patch('sys.argv',['external_probe.py','--corpus',str(corpus),'--pages','1']):
                with self.assertRaisesRegex(RuntimeError,'Incomplete source page'): main()
            self.assertFalse(list(root.glob('wikisource-diagnostic-*/probe.jsonl')))
