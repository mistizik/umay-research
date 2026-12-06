import contextlib, hashlib, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from refine_inventory import main, refine, load_lineage


class RefineTest(unittest.TestCase):
    def test_directed_benchmark_signal_moves_candidate_to_review_once(self):
        row={'id':'org/data','status':'candidate','score':35,'card_signals':[],'tags':''}
        indirect={'upstream_has_possible_benchmark_signal':False,'component_has_possible_benchmark_signal':True}
        self.assertEqual(refine(row,indirect)['status'],'candidate')
        link={'upstream_has_possible_benchmark_signal':True}
        result=refine(row,link);self.assertEqual(result['status'],'review');self.assertEqual(result['score'],15)
        self.assertEqual(refine(result,link)['score'],15)
        self.assertEqual(result['card_signals'].count('possible_benchmark_upstream'),1)

    def test_lineage_hash_and_inventory_match_are_required(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp);lineage=root/'lineage.jsonl';summary=root/'summary.json'
            lineage.write_text(json.dumps({'id':'org/data','status':'candidate','upstream_has_possible_benchmark_signal':True})+'\n')
            digest=hashlib.sha256(lineage.read_bytes()).hexdigest()
            summary.write_text(json.dumps({'inventory_sha256':'source','local_lineage_sha256':digest}))
            self.assertIn('org/data',load_lineage(lineage,summary,'source')[0])
            with self.assertRaisesRegex(ValueError,'does not match'):load_lineage(lineage,summary,'other')
            lineage.write_text('changed')
            with self.assertRaisesRegex(ValueError,'does not match'):load_lineage(lineage,summary,'source')

    def test_adds_signals_without_mutating_input(self):
        row={'id':'org/data','status':'candidate','score':35,'card_signals':[],
             'tags':'language:tr|modality:text|machine-translation|legal'}
        result=refine(row)
        self.assertEqual(row['card_signals'],[]);self.assertEqual(row['status'],'candidate')
        self.assertEqual(result['status'],'review')
        self.assertIn('synthetic_or_generated_claim',result['card_signals'])

    def test_duplicate_input_never_publishes_output(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp);source=root/'source.jsonl';output=root/'out.jsonl';summary=root/'summary.json'
            row={'id':'org/data','status':'candidate','score':35,'card_signals':[],'tags':'legal'}
            source.write_text((json.dumps(row)+'\n')*2)
            argv=['refine_inventory.py',str(source),'--output',str(output),'--summary',str(summary)]
            with patch('refine_inventory.DATA',root),patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'Duplicate'):main()
            self.assertFalse(output.exists());self.assertFalse(summary.exists())
            self.assertTrue((root/'out.jsonl.partial').exists())
