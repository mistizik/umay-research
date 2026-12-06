import contextlib, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from refine_inventory import main, refine


class RefineTest(unittest.TestCase):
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
